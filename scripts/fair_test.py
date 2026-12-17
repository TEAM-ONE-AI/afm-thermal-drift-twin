"""A blind exam for the twin. Anyone can repeat it with their own seed or their own heating plan.

    uv run python -m scripts.fair_test --seed 20261220           # the headline test (fresh seed, run once)
    uv run python -m scripts.fair_test --hard --seed 20261221    # the harder test (see HarderInstrument)
    uv run python -m scripts.fair_test --seed 7                  # other microscopes, other heating plans
    uv run python -m scripts.fair_test --seed 7 --plan 45 8 20 5 # rise K, heating K/min, hold min, cooling K/min

Three steps run as separate programs, so the answers cannot reach the model:
1. set      draws microscopes and heating plans at random and writes only what a user could measure. From the fixed
            setup run: sensor readings, one tracked spot, a reference image taken in equilibrium and the scans taken
            while heating. From the new run: the plan (four numbers; the rest after cooling is 60 min), and two scans
            (lines along x, then along y).
2. answer   reads only those questions, fits the twin, writes its predictions and locks them with a SHA-256 checksum,
            the code commit, the settings checksum and the mode.
3. mark     checks the lock, draws the same microscopes again, runs them on the new plans and scores the predictions.

The images (about 0.5 GB) are deleted after marking; the seed brings them back.
"""

import argparse
import copy
import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import replace

import numpy as np

from scripts.compare_models import (
    CONFIG,
    ForeignInstrument,
    base_model,
    constant_speed_error,
    levelled_error,
    scan_error,
    setpoint_of,
)
from thermal_drift_twin import figures, images
from thermal_drift_twin.instrument import DriftModel, hidden_instrument, track_feature
from thermal_drift_twin.paths import RESULTS, ROOT
from thermal_drift_twin.rivals import DelayedResponse, Record, low_pass
from thermal_drift_twin.surface import surface_height
from thermal_drift_twin.thermal import ThermalNetwork
from thermal_drift_twin.twin import Calibration, drift_at, heating

PER_KIND, KEEP_EVERY_S, SLICES = 20, 4, 8
SETUP = tuple(CONFIG["programmes"]["setup"].values())
# rise K, heating K/min, hold min, cooling K/min: lowest and highest value that can be drawn
PLAN_RANGE = np.array([[20, 60], [2, 20], [5, 60], [3, 10]], float)


class GradualInstrument:
    """Heat spreads gradually: every part except the stage is a rod of eight slices joined end to end.

    The twin gives each part one temperature. Here each part has a hot and a cold end,
    and each slice expands on its own.
    """

    def __init__(self, rng):
        tw, ins = CONFIG["twin"], CONFIG["instrument"]
        slices = {p: [p] + [f"{p}/{i}" for i in range(1, SLICES)] for p in tw["heat_capacity_J_per_K"]}
        slices["stage"] = ["stage"]
        capacity, links, drift = {}, {}, {}
        for part, names in slices.items():
            total, push = tw["heat_capacity_J_per_K"][part] * rng.lognormal(0, 0.3), tw["drift_nm_per_K"][part]
            shares = rng.dirichlet(np.full(len(names), 2.0))
            for name, share in zip(names, shares):
                capacity[name] = total / len(names)
                drift[name] = np.array(push) * rng.normal(1, 0.3, 3) * share
            spreading_s = np.exp(rng.uniform(np.log(60), np.log(600)))  # time for heat to cross the part
            links |= {f"{a}-{b}": len(names) * total / spreading_s for a, b in zip(names, names[1:])}
        somewhere = lambda part: part if part == "ambient" else slices[part][rng.integers(len(slices[part]))]
        for link, conductance in tw["conductance_W_per_K"].items():
            links["-".join(somewhere(p) for p in link.split("-"))] = conductance * rng.lognormal(0, 0.3)
        self.config = copy.deepcopy(CONFIG)
        for sensor, mixture in CONFIG["sensors"]["mixture"].items():
            self.config["sensors"]["mixture"][sensor] = {somewhere(p): share for p, share in mixture.items()}
        network = ThermalNetwork(capacity, links, ins["quadratic_loss_W_per_K2"] * rng.uniform(0.5, 2))
        self.inner = DriftModel(network, drift, self.config)
        self.run_setpoint, self.read_sensors = self.inner.run_setpoint, self.inner.read_sensors


KINDS = {
    "like our model": lambda rng: hidden_instrument(CONFIG, rng),
    "wired at random": ForeignInstrument,
    "heat spreads gradually": GradualInstrument,
}


class HarderInstrument:
    """The --hard exam: the same three kinds, made less like the twin's assumptions.

    Textbook values are off on purpose, and unequally: every heat capacity, link and drift per kelvin gets its own
    factor (on average x1.4, x0.7 and x1.25, each spread by a factor of about 1.6), so the ratios between parts
    change too. The controller gains and the thermometer lag differ per microscope. Every microscope has creep (a
    share of the drift that follows the temperature with a 15 min delay), a random walk (stochastic drift that no
    model can forecast) and a slow swing of the room temperature that moves the sample by tens of nm.
    """

    BIAS = dict(heat_capacity=1.4, conductance=0.7, drift=1.25)
    SPREAD = 0.5  # sigma of the log of each part's own factor
    WALK_NM_PER_SQRT_S = np.array([0.03, 0.03, 0.02])
    ROOM_NM = np.array([10.0, 10.0, 20.0])  # typical amplitude of the room-temperature swing

    def __init__(self, instrument, rng):
        inner = getattr(instrument, "inner", instrument)
        net = inner.network
        factor = lambda centre: centre * rng.lognormal(0, self.SPREAD)
        network = ThermalNetwork(
            {k: v * factor(self.BIAS["heat_capacity"]) for k, v in net.heat_capacity.items()},
            {k: v * factor(self.BIAS["conductance"]) for k, v in net.conductance.items()},
            net.quadratic_loss,
        )
        config = copy.deepcopy(inner.config)
        config["controller"]["proportional_W_per_K"] *= rng.uniform(0.5, 2)
        config["controller"]["integral_W_per_K_s"] *= rng.uniform(0.5, 2)
        config["sensors"]["lag_s"] *= rng.uniform(0.5, 3)
        drift = {b: d * self.BIAS["drift"] * rng.lognormal(0, self.SPREAD, 3) for b, d in zip(net.bodies, inner.drift)}
        self.inner, self.config = DriftModel(network, drift, config), config
        self.outer = instrument if instrument is not inner else None  # keeps the creep of "wired at random"
        self.creep, self.walk_seed = rng.uniform(0.05, 0.15), int(rng.integers(2**31))
        self.room = (rng.normal(0, self.ROOM_NM), 60 * rng.uniform(60, 180), rng.uniform(0, 2 * np.pi))

    def run_setpoint(self, t, setpoint):
        result = self.inner.run_setpoint(t, setpoint)
        moved = result["displacement_nm"]
        if self.outer is not None and hasattr(self.outer, "creep"):
            moved = moved * (1 - self.outer.creep) + self.outer.creep * low_pass(moved, 900, t[1] - t[0])
        moved = moved * (1 - self.creep) + self.creep * low_pass(moved, 900, t[1] - t[0])
        walk_rng = np.random.default_rng([self.walk_seed, len(t)])  # the same run gives the same walk when marked
        steps = walk_rng.normal(0, 1, (len(t), 3)) * self.WALK_NM_PER_SQRT_S * np.sqrt(t[1] - t[0])
        amplitude, period_s, phase = self.room
        room = amplitude * np.sin(2 * np.pi * t / period_s + phase)[:, None]
        return result | {"displacement_nm": moved + np.cumsum(steps, 0) + room - room[0]}

    def read_sensors(self, result, rng):
        return self.inner.read_sensors(result, rng)


HARD = "--hard" in sys.argv
HARD_IMAGES = dict(noise_nm=1.5, line_offset_nm=1.0, reference_drift_nm_per_s=(0.01, 0.01, 0.005))


def draw(seed, number, plan):
    """One hidden microscope and one heating plan, both from the seed."""
    rng = np.random.default_rng([seed, number])
    instrument = list(KINDS.values())[number // PER_KIND](rng)
    if HARD:
        instrument = HarderInstrument(instrument, rng)
    low, high = np.log(PLAN_RANGE).T
    drawn = np.exp(rng.uniform(low, high)).round(1)
    return instrument, (tuple(plan) if plan else tuple(drawn.tolist())) + (60.0,), rng


METHODS = (
    "live sensors",
    "no physics, fitted to images",
    "model fitted to sensors",
    "model fitted to images and sensors",
    "flexible model fitted to images",
    "model fitted to images",
)
SCAN = CONFIG["scan"]
SCAN_S = SCAN["pixels"] / SCAN["line_rate_Hz"]
REFERENCE_AXIS = np.arange(-800.0, 2801.0, 7.0)  # larger than a scan, because the sample moves while it is heated
IMAGE_ERROR_NM = tuple(CONFIG["calibration"]["image_error_nm"])
TRUST_NM = CONFIG["calibration"]["trust_nm"]


def at_times(t, values):
    """Drift at any time, from values given at times t."""
    return lambda when: np.stack([np.interp(when, t, v) for v in np.asarray(values, float).T], -1)


def pair_times(start_s):
    """Pixel positions and times of two scans in a row: lines along x, then along y."""
    for n, direction in enumerate("xy"):
        x, y, time = images.raster(SCAN, direction)
        yield x, y, time + start_s + n * SCAN_S, direction


def simulate_calibration(seed=3, number=0):
    """A calibration run on one hidden microscope: what a user would record to fit the twin.

    Returns the Calibration, the hidden microscope (to compare with the truth) and a new heating plan for it.
    """
    microscope, new_plan, rng = draw(seed, number, None)
    t, setpoint = heating(SETUP)
    result = microscope.run_setpoint(t, setpoint)
    noise = SCAN["height_noise_nm"]

    def take(x, y, time, drift):
        return images.record(surface_height, x, y, time, drift, rng, noise).astype(np.float32)

    wide = np.meshgrid(REFERENCE_AXIS, REFERENCE_AXIS)
    reference = take(*wide, 0 * wide[0], lambda when: np.zeros((*np.shape(when), 3)))
    x, y, time = images.raster(SCAN)
    starts = np.arange(int(t[-1] // SCAN_S)) * SCAN_S
    moved = drift_at(t, result["displacement_nm"])
    scans = np.array([take(x, y, time + s, moved) for s in starts])
    sensors = microscope.read_sensors(result, rng)[1]
    return Calibration(SETUP, reference, REFERENCE_AXIS, scans, starts, sensors), microscope, tuple(new_plan)


def record(x, y, time, drift, rng):
    """What the microscope records; in the --hard exam with more noise and a random height offset per line."""
    if not HARD:
        return images.record(surface_height, x, y, time, drift, rng, SCAN["height_noise_nm"]).astype(np.float32)
    height = images.record(surface_height, x, y, time, drift, rng, HARD_IMAGES["noise_nm"])
    height += rng.normal(0, HARD_IMAGES["line_offset_nm"], (height.shape[0], 1))
    return height.astype(np.float32)


def set_questions(folder, seed, plan):
    (folder / "images").mkdir(exist_ok=True)
    questions, live, plans, starts = {}, {}, [], []
    for n in range(PER_KIND * len(KINDS)):
        instrument, new_plan, rng = draw(seed, n, plan)
        t, setpoint = setpoint_of([SETUP])
        result = instrument.run_setpoint(t, setpoint)
        questions[f"sensors_{n}"] = instrument.read_sensors(result, rng)[1]
        questions[f"track_t_{n}"], questions[f"track_{n}"] = track_feature(instrument, result, rng)
        new_t, new_setpoint = setpoint_of([new_plan])
        new_result = instrument.run_setpoint(new_t, new_setpoint)
        live[f"sensors_{n}"] = instrument.read_sensors(new_result, rng)[1]
        rise, rate, hold = new_plan[:3]
        plans.append(new_plan)
        starts.append(float(rng.uniform(0, 60 * (rise / rate + hold))))  # a moment while heating or holding
        take = lambda x, y, time, drift: record(x, y, time, drift, rng)
        still = lambda time: np.zeros((*np.shape(time), 3))
        if HARD:  # the reference is not quite still: a slow drift while it is recorded, one line per second
            speed = np.array(HARD_IMAGES["reference_drift_nm_per_s"])
            still = lambda time: (np.arange(len(REFERENCE_AXIS))[:, None, None] + 0 * time[..., None]) * speed
        wide = np.meshgrid(REFERENCE_AXIS, REFERENCE_AXIS)
        x, y, time = images.raster(SCAN)
        drift = at_times(t, result["displacement_nm"])
        heated = [take(x, y, time + k * SCAN_S, drift) for k in range(int(t[-1] // SCAN_S))]
        new_drift = at_times(new_t, new_result["displacement_nm"])
        pair = [take(px, py, when, new_drift) for px, py, when, _ in pair_times(starts[-1])]
        reference = take(*wide, np.zeros_like(wide[0]), still)
        np.savez(folder / "images" / f"{n}.npz", reference=reference, heated=heated, pair=pair)
    np.savez_compressed(folder / "questions.npz", plans=np.array(plans), pair_start_s=np.array(starts), **questions)
    np.savez_compressed(folder / "sensors_during_the_new_run.npz", **live)  # for the live-sensor rival only


def run_facts():
    """What the predictions were made with: the code version, the settings and the mode of the exam."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "src", "scripts", "config"], cwd=ROOT, capture_output=True, text=True
        ).stdout
    except OSError:
        commit, dirty = "unknown", ""
    return {
        "commit": (commit or "unknown") + (" with uncommitted changes" if dirty.strip() else ""),
        "config_sha256": checksum(ROOT / "config" / "config.toml"),
        "mode": "hard" if HARD else "standard",
    }


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def answer_one(folder, n):
    questions, pictures = np.load(folder / "questions.npz"), np.load(folder / "images" / f"{n}.npz")
    t, setpoint = setpoint_of([SETUP])
    sensors, track_t, track = (questions[f"{k}_{n}"] for k in ("sensors", "track_t", "track"))
    new_t, new_setpoint = setpoint_of([tuple(questions["plans"][n])])

    # read the drift out of the images, then fit the twin to it
    x, y, time = images.raster(SCAN)
    heated = [(x, y, time + k * SCAN_S, picture) for k, picture in enumerate(pictures["heated"])]
    seen_t, seen, _ = images.drift_from_images(images.Reference(REFERENCE_AXIS, pictures["reference"]), heated)
    from_images = Record(t, setpoint, sensors, seen_t.astype(int), seen)
    from_spot = Record(t, setpoint, sensors, track_t, track)
    image_twin = replace(base_model(), track_error_nm=IMAGE_ERROR_NM, use_sensors=False)
    forecast = image_twin.fitted(from_images).predict(new_t, new_setpoint)
    both = replace(base_model(), track_error_nm=IMAGE_ERROR_NM, use_sensors=True)  # thermometers fit the links too
    flexible = replace(image_twin, flexible=True)  # hidden bodies on the links and weak hidden connections
    out = {
        "model fitted to images": forecast,
        "model fitted to images and sensors": both.fitted(from_images).predict(new_t, new_setpoint),
        "flexible model fitted to images": flexible.fitted(from_images).predict(new_t, new_setpoint),
        "model fitted to sensors": base_model().fitted(from_spot).predict(new_t, new_setpoint),
    }
    live = np.load(folder / "sensors_during_the_new_run.npz")[f"sensors_{n}"]
    out["live sensors"] = DelayedResponse(use_sensors=True).fitted(from_images).predict(new_t, new_setpoint, live)
    no_physics = DelayedResponse(use_sensors=False).fitted(from_images)  # same image drift, no heat model
    out["no physics, fitted to images"] = no_physics.predict(new_t, new_setpoint, None)
    out = {name: values[::KEEP_EVERY_S].astype(np.float32) for name, values in out.items()}

    # two scan directions: with the forecast as a start, and without any model
    views = list(pair_times(float(questions["pair_start_s"][n])))
    scans = [(p.astype(float), when, way) for p, (_, _, when, way) in zip(pictures["pair"], views)]
    nothing = lambda time: np.zeros((*np.shape(time), 3))
    for name, start in (("model", at_times(new_t, forecast)), ("no model", nothing)):
        drifts, (before, after) = images.agree(SCAN, scans, [start, start])
        lines = [when[:, 0] for _, _, when, _ in views]
        out[f"pair, {name}"] = np.concatenate([d(when) for d, when in zip(drifts, lines)])
        out[f"pair, {name}, agreement_nm"] = np.array([before, after])
    np.savez(folder / "images" / f"answer_{n}.npz", **out)


def answer(folder):
    """Share the microscopes over ten plain child processes, then collect and lock."""
    total, shares = PER_KIND * len(KINDS), 10
    children = [
        subprocess.Popen(
            [sys.executable, "-m", "scripts.fair_test", *sys.argv[1:], "--share", str(k), str(shares)], cwd=ROOT
        )
        for k in range(shares)
    ]
    if any([child.wait() for child in children]):
        raise RuntimeError("a share of the answers failed")
    answers = {n: np.load(folder / "images" / f"answer_{n}.npz") for n in range(total)}
    np.savez_compressed(folder / "predictions.npz", **{f"{n}|{k}": a[k] for n, a in answers.items() for k in a.files})
    lines = [f"{checksum(folder / 'predictions.npz')}  predictions.npz", *(f"{k}: {v}" for k, v in run_facts().items())]
    (folder / "lock.txt").write_text("\n".join(lines) + "\n")


def pair_error(found, truth):
    """Error of the pixel positions and heights in a pair of scans, apart from one common offset (rms, nm)."""
    gap = found - truth
    gap = gap - gap.mean(0)
    return float(np.sqrt(np.mean(np.sum(gap[:, :2] ** 2, 1)))), float(np.sqrt(np.mean(gap[:, 2] ** 2)))


def mark(folder, seed, plan):
    if checksum(folder / "predictions.npz") != (folder / "lock.txt").read_text().split()[0]:
        raise RuntimeError("the predictions were changed after they were locked")
    locked, starts = np.load(folder / "predictions.npz"), np.load(folder / "questions.npz")["pair_start_s"]
    rows = []
    for n in range(PER_KIND * len(KINDS)):
        instrument, new_plan, _ = draw(seed, n, plan)
        t, setpoint = setpoint_of([new_plan])
        truth = instrument.run_setpoint(t, setpoint)["displacement_nm"]
        errors = {"no correction": scan_error(0 * truth, truth), "constant speed": constant_speed_error(truth)}
        bend = levelled_error(0 * truth, truth)  # a constant speed is a straight line, so it leaves the whole bend
        levelled = {"no correction": bend, "constant speed": bend}
        for name in METHODS:
            guess = at_times(t[::KEEP_EVERY_S], locked[f"{n}|{name}"])(t)
            errors[name], levelled[name] = scan_error(guess, truth), levelled_error(guess, truth)
        when = np.concatenate([time[:, 0] for _, _, time, _ in pair_times(float(starts[n]))])
        true_pair, forecast = at_times(t, truth)(when), locked[f"{n}|model fitted to images"]
        pair = {"no correction": pair_error(0 * true_pair, true_pair)}
        pair["forecast only"] = pair_error(at_times(t[::KEEP_EVERY_S], forecast)(when), true_pair)
        agreement = {}
        for name in ("model", "no model"):
            agreement[name] = float(locked[f"{n}|pair, {name}, agreement_nm"][1])
            pair[f"two directions, {name}"] = pair_error(locked[f"{n}|pair, {name}"], true_pair)
        pair["two directions if they agree, else forecast"] = pair[
            "two directions, model" if agreement["model"] < TRUST_NM else "forecast only"
        ]
        rows.append(
            dict(
                kind=list(KINDS)[n // PER_KIND],
                plan=new_plan,
                sideways_height_nm=errors,
                levelled_sideways_height_nm=levelled,
                pair_start_min=round(float(starts[n]) / 60, 1),
                pair_sideways_height_nm=pair,
                pair_agreement_nm=agreement,
            )
        )
    table = lambda group, key: {
        m: dict(
            median=np.median([g[key][m] for g in group], 0).round(2).tolist(),
            worst=np.max([g[key][m] for g in group], 0).round(2).tolist(),
        )
        for m in group[0][key]
    }
    summary = {}
    for kind in [*KINDS, "all"]:
        group = [r for r in rows if kind in ("all", r["kind"])]
        ours = [r["sideways_height_nm"]["model fitted to images"][1] for r in group]
        summary[kind] = dict(
            microscopes=len(group),
            one_scan=table(group, "sideways_height_nm"),
            one_scan_levelled=table(group, "levelled_sideways_height_nm"),
            pair=table(group, "pair_sideways_height_nm"),
            our_height_better_than={
                m: sum(o < r["sideways_height_nm"][m][1] for o, r in zip(ours, group))
                for m in group[0]["sideways_height_nm"]
                if m != "model fitted to images"
            },
            two_directions_agree={
                m: sum(r["pair_agreement_nm"][m] < TRUST_NM for r in group) for m in ("model", "no model")
            },
        )
    out = {"seed": seed, "locked_predictions_sha256": checksum(folder / "predictions.npz")} | run_facts()
    out |= {"summary": summary}
    (folder / "marks.json").write_text(json.dumps(out | {"rows": rows}, indent=1))
    figures.fair_test(folder / "11_fair_test.png", rows)
    shutil.rmtree(folder / "images")
    for kind, part in summary.items():
        print(kind, json.dumps(part))


def main():
    parser = argparse.ArgumentParser(description="Blind exam for the twin")
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--plan", type=float, nargs=4, metavar=("RISE", "HEATING", "HOLD", "COOLING"))
    parser.add_argument("--step", choices=("set", "answer", "mark"))
    parser.add_argument("--hard", action="store_true", help="biased microscopes, creep, random walk, worse images")
    parser.add_argument("--share", type=int, nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    name = ("hard_" if args.hard else "") + f"seed_{args.seed}"
    name += "_plan_" + "_".join(f"{v:g}" for v in args.plan) if args.plan else ""
    folder = RESULTS / "fair_test" / name
    folder.mkdir(parents=True, exist_ok=True)
    if args.share:
        for n in range(PER_KIND * len(KINDS))[args.share[0] :: args.share[1]]:
            answer_one(folder, n)
    elif args.step is None:
        for step in ("set", "answer", "mark"):
            subprocess.run(
                [sys.executable, "-m", "scripts.fair_test", *sys.argv[1:], "--step", step], check=True, cwd=ROOT
            )
    elif args.step == "set":
        set_questions(folder, args.seed, args.plan)
    elif args.step == "answer":
        answer(folder)
    else:
        mark(folder, args.seed, args.plan)


if __name__ == "__main__":
    main()
