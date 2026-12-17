"""Is the six-body twin the right model? Remove its parts, try rivals, and score all on unseen programmes.

uv run python -m scripts.compare_models     # writes reports/model_comparison.json and two figures

Every model sees the same single record (the setup programme) of each stand-in instrument.
"""

import json
import subprocess
import sys
import time
from dataclasses import replace

import numpy as np

from thermal_drift_twin import figures
from thermal_drift_twin.instrument import DriftModel, hidden_instrument, track_feature
from thermal_drift_twin.paths import CONFIG, RESULTS, ROOT
from thermal_drift_twin.rivals import DelayedResponse, HeatModel, Record, low_pass, rewired, without_body, without_link
from thermal_drift_twin.thermal import HeatingProgramme, ThermalNetwork

SEED, SCAN_S, SPEED_WINDOW_S = 777, 256, 120
NUMBER_RELATED, NUMBER_FOREIGN, NUMBER_REWIRED, NUMBER_RESTARTS = 8, 8, 20, 30
# (rise K, heating K/min, hold min, cooling K/min, rest min); a list is run back to back
UNSEEN = {
    "hot and fast": [(55, 10, 15, 6, 60)],
    "gentle": [(20, 2, 60, 2, 60)],
    "short spike": [(40, 20, 5, 10, 60)],
    "two pulses": [(30, 6, 10, 6, 10), (50, 6, 20, 6, 60)],
}


def base_model():
    tw = CONFIG["twin"]
    drift = {k: np.array(v) for k, v in tw["drift_nm_per_K"].items()}
    links, capacity = dict(tw["conductance_W_per_K"]), dict(tw["heat_capacity_J_per_K"])
    return HeatModel(capacity, links, drift, CONFIG["sensors"]["mixture"], CONFIG)


def candidates():
    full = base_model()
    bodies = [b for b in full.capacity if b != "stage"]
    three = without_body(without_body(without_body(full, "sample"), "tip_mount"), "scanner")
    models = {
        "Full twin (6 bodies)": full,
        "Nothing fitted": replace(full, fit_links=False, fit_drift=False),
        "Links fitted, nm/K not": replace(full, fit_drift=False),
        "nm/K fitted, links not": replace(full, fit_links=False),
        "No pull to textbook values": replace(full, prior_scale=20.0),
        "Only sensor S2": replace(full, sensors_used=(1,)),
        "Only sensor S1": replace(full, sensors_used=(0,)),
        "Perfect stage, no controller": replace(full, perfect_stage=True),
        "Extra: heat loss growing with T²": replace(full, fit_loss=True),
        "3 bodies (stage, holder, frame)": three,
        "2 bodies (stage, holder)": without_body(three, "frame"),
    }
    models |= {f"No {b.replace('_', ' ')}": without_body(full, b) for b in bodies}
    models |= {f"No {k.replace('_', ' ').replace('-', ' to ')} link": without_link(full, k) for k in full.links}
    models |= {f"Wrong wiring {i + 1}": rewired(full, np.random.default_rng(SEED + i)) for i in range(NUMBER_REWIRED)}
    models["No physics: delayed setpoint"] = DelayedResponse()
    models["No physics: curved (Gaussian process)"] = DelayedResponse(curved=True)
    models["No physics: live sensors"] = DelayedResponse(use_sensors=True)
    return models


class ForeignInstrument:
    """Unlike the twin: eight bodies wired at random, extra heat loss, and creep that outlasts the temperature."""

    def __init__(self, rng):
        tw, ins = CONFIG["twin"], CONFIG["instrument"]
        capacity = {k: v * rng.lognormal(0, 0.3) for k, v in tw["heat_capacity_J_per_K"].items()}
        capacity |= {"clamp": 60 * rng.lognormal(0, 0.5), "cover": 200 * rng.lognormal(0, 0.5)}
        shell = HeatModel(capacity, {f"fill-{i}": 0.0 for i in range(13)}, {}, {}, CONFIG)
        wiring = rewired(replace(shell, links=dict.fromkeys(shell.links, 0.05)), rng).links
        links = {k: 0.05 * rng.lognormal(0, 0.6) for k in wiring}
        links |= {"stage-sample": 0.5, "frame-ambient": 0.8 * rng.lognormal(0, 0.3)}
        drift = {b: np.array(v) * rng.normal(1, 0.4, 3) for b, v in tw["drift_nm_per_K"].items()}
        drift |= {b: rng.normal(0, (15, 15, 60)) for b in ("clamp", "cover")}
        network = ThermalNetwork(capacity, links, ins["quadratic_loss_W_per_K2"] * rng.uniform(0.5, 2))
        self.inner, self.creep, self.config = DriftModel(network, drift, CONFIG), rng.uniform(0.05, 0.15), CONFIG

    def run_setpoint(self, t, setpoint):
        result = self.inner.run_setpoint(t, setpoint)
        slow = low_pass(result["displacement_nm"], 900, t[1] - t[0])
        return result | {"displacement_nm": result["displacement_nm"] * (1 - self.creep) + self.creep * slow}

    def read_sensors(self, result, rng):
        return self.inner.read_sensors(result, rng)


def setpoint_of(parts):
    pieces = [HeatingProgramme(*p) for p in parts]
    values = [p.setpoint(np.arange(0, p.corner_times_s()[-1])) for p in pieces] + [np.zeros(1)]
    values = np.concatenate(values)
    values = values[: 10 * ((len(values) - 1) // 10) + 1]
    return np.arange(len(values), dtype=float), values


def make_case(number):
    rng = np.random.default_rng([SEED, number])
    instrument = hidden_instrument(CONFIG, rng) if number < NUMBER_RELATED else ForeignInstrument(rng)
    setup = tuple(CONFIG["programmes"]["setup"].values())
    t, setpoint = setpoint_of([setup])
    result = instrument.run_setpoint(t, setpoint)
    _, sensors = instrument.read_sensors(result, rng)
    record = Record(t, setpoint, sensors, *track_feature(instrument, result, rng))
    tests = {}
    for name, parts in UNSEEN.items():
        t, setpoint = setpoint_of(parts)
        result = instrument.run_setpoint(t, setpoint)
        tests[name] = (t, setpoint, instrument.read_sensors(result, rng)[1], result["displacement_nm"])
    return record, tests


def scan_error(predicted, truth):
    """Typical mistake in the movement during one scan, for scans started every minute: (sideways, height) in nm."""
    gap = predicted - truth
    moved = gap[SCAN_S::60] - gap[:-SCAN_S:60]
    return float(np.sqrt(np.mean(moved[:, 0] ** 2 + moved[:, 1] ** 2))), float(np.sqrt(np.mean(moved[:, 2] ** 2)))


def levelled_error(predicted, truth, every_s=4):
    """The bend: what is left of the missed drift inside each scan after removing its best straight line in time.

    A straight line in time is a steady drift: in z a plane, which levelling removes anyway; sideways a uniform
    shear or stretch, which a linear drift correction removes. What is left bends the image. Scans start every
    minute; returns (sideways, height) rms in nm.
    """
    gap = predicted - truth
    inside = np.arange(0, SCAN_S + 1, every_s)
    line = np.vstack([np.ones_like(inside), inside]).T.astype(float)
    starts = np.arange(0, len(gap) - SCAN_S, 60)
    windows = gap[starts[:, None] + inside[None, :]]  # [scan, time, xyz]
    fit = np.einsum("ij,sjk->sik", np.linalg.pinv(line), windows)
    left = windows - np.einsum("ti,sik->stk", line, fit)
    mean_square = (left**2).mean(1)  # [scan, xyz]
    return float(np.sqrt(mean_square[:, :2].sum(1).mean())), float(np.sqrt(mean_square[:, 2].mean()))


def constant_speed_error(truth):
    """The simple rival, on the same scans: the drift keeps the (noise-free) speed of the last two minutes."""
    history = np.vstack([np.zeros((SPEED_WINDOW_S, 3)), truth])  # nothing moves before the programme starts
    speed = (truth - history[: len(truth)]) / SPEED_WINDOW_S
    missed = truth[SCAN_S::60] - truth[:-SCAN_S:60] - SCAN_S * speed[:-SCAN_S:60]
    return float(np.sqrt(np.mean(missed[:, 0] ** 2 + missed[:, 1] ** 2))), float(np.sqrt(np.mean(missed[:, 2] ** 2)))


def cooling_forecast_error(model, record):
    """Uses the setup record only: fit on heating and hold, predict cooling. In units of the tracking noise."""
    setup = HeatingProgramme(**CONFIG["programmes"]["setup"])
    early = record.until(setup.corner_times_s()[2], CONFIG["sensors"]["sample_every_s"])
    predicted = model.fitted(early).predict(record.t, record.setpoint, record.sensors)
    late = record.track_t > early.t[-1]
    gap = predicted[np.searchsorted(record.t, record.track_t[late])] - record.track[late]
    return float(np.sqrt(np.mean((gap / CONFIG["instrument"]["track_noise_nm"]) ** 2)))


def score(job):
    name, number = job
    record, tests = make_case(number)
    forecast = cooling_forecast_error(candidates()[name], record)
    model = candidates()[name].fitted(record)
    errors = {k: scan_error(model.predict(t, s, sensors), truth) for k, (t, s, sensors, truth) in tests.items()}
    return name, number, forecast, errors


def restart(number):
    """Refit the full twin to one record from a randomly disturbed textbook. Are the answers unique?"""
    record, tests = make_case(0)
    rng, full = np.random.default_rng([SEED, 99, number]), base_model()
    links = {k: g * rng.lognormal(0, 0.8) for k, g in full.links.items()}
    drift = {k: v * rng.normal(1, 0.5, 3) for k, v in full.drift.items()}
    model = replace(full, links=links, drift=drift).fitted(record)
    t, setpoint, _, truth = tests["hot and fast"]
    misfit = model.predict(record.t, record.setpoint)[np.searchsorted(record.t, record.track_t)] - record.track
    return {
        "peak_K": dict(zip(full.capacity, model.run(t, setpoint).max(0).round(2).tolist())),
        "links": {k: round(v, 4) for k, v in model.links.items()},
        "scan_error_nm": scan_error(model.predict(t, setpoint), truth),
        "fit_error_in_noise_units": float(np.sqrt(np.mean((misfit / CONFIG["instrument"]["track_noise_nm"]) ** 2))),
        "peak_drift_nm": np.abs(model.predict(t, setpoint)).max(0).round(1).tolist(),
    }


def summarise(rows, numbers):
    """Median errors, and each model's height error relative to the full twin on the same instrument."""
    table = {}
    height = lambda name, i: np.exp(np.mean([np.log(e[1]) for e in rows[name, i][1].values()]))
    side = lambda name, i: np.exp(np.mean([np.log(e[0]) for e in rows[name, i][1].values()]))
    for name in dict.fromkeys(n for n, _ in rows):
        ratio = [height(name, i) / height("Full twin (6 bodies)", i) for i in numbers]
        ratio_side = [side(name, i) / side("Full twin (6 bodies)", i) for i in numbers]
        table[name] = {
            "sideways_nm": float(np.median([side(name, i) for i in numbers])),
            "height_nm": float(np.median([height(name, i) for i in numbers])),
            "height_ratio": float(np.exp(np.mean(np.log(ratio)))),
            "sideways_ratio": float(np.exp(np.mean(np.log(ratio_side)))),
            "beats_full_height": int(np.sum(np.array(ratio) < 1)),
            "beats_full_sideways": int(np.sum(np.array(ratio_side) < 1)),
            "cooling_forecast": float(np.median([rows[name, i][0] for i in numbers])),
        }
    return table


def all_jobs():
    everyone = range(NUMBER_RELATED + NUMBER_FOREIGN)
    return [("score", (n, i)) for i in everyone for n in candidates()] + [
        ("restart", i) for i in range(NUMBER_RESTARTS)
    ]


def work(part, parts):
    """One share of the jobs, printed as JSON lines."""
    for kind, job in all_jobs()[part::parts]:
        print(json.dumps([kind, score(job) if kind == "score" else restart(job)]), flush=True)


def run_in_parallel(parts=10):
    """Plain child processes, because some sandboxes forbid Python's process pools."""
    command = [sys.executable, "-m", "scripts.compare_models"]
    children = [
        subprocess.Popen([*command, str(i), str(parts)], stdout=subprocess.PIPE, text=True, cwd=ROOT)
        for i in range(parts)
    ]
    lines = [json.loads(line) for child in children for line in child.communicate()[0].splitlines()]
    if len(lines) != len(all_jobs()):
        raise RuntimeError(f"only {len(lines)} of {len(all_jobs())} jobs finished")
    return [x for k, x in lines if k == "score"], [x for k, x in lines if k == "restart"]


def main():
    started = time.time()
    related, foreign = range(NUMBER_RELATED), range(NUMBER_RELATED, NUMBER_RELATED + NUMBER_FOREIGN)
    done, restarts = run_in_parallel()
    order = list(candidates())
    done.sort(key=lambda d: order.index(d[0]))
    rows = {(n, i): (forecast, errors) for n, i, forecast, errors in done}
    without_model = {"uncorrected": {}, "constant_speed": {}}
    for label, group in (("related", related), ("foreign", foreign)):
        truths = [[x[3] for x in make_case(i)[1].values()] for i in group]
        for name, rule in (("uncorrected", lambda d: scan_error(0 * d, d)), ("constant_speed", constant_speed_error)):
            errors = np.array([[rule(d) for d in case] for case in truths])
            without_model[name][label] = np.median(np.exp(np.log(errors).mean(1)), axis=0).tolist()
    out = {
        "instruments": {"related": len(related), "foreign": len(foreign)},
        "unseen_programmes": UNSEEN,
        "uncorrected_sideways_height_nm": without_model["uncorrected"],
        "constant_speed_sideways_height_nm": without_model["constant_speed"],
        "related": summarise(rows, related),
        "foreign": summarise(rows, foreign),
        "restarts": restarts,
        "seconds": round(time.time() - started),
    }
    (RESULTS / "model_comparison.json").write_text(json.dumps(out, indent=1))
    figures.model_comparison(RESULTS / "7_model_comparison.png", out)
    figures.restarts(RESULTS / "8_many_fits_same_drift.png", restarts)


if __name__ == "__main__":
    work(int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else main()
