"""Run everything: fit the twin on one heating programme, predict another, image, and write reports/.

uv run python -m scripts.run
"""

import hashlib
import json
import platform
from dataclasses import replace
from datetime import UTC, datetime
from importlib.metadata import version

import numpy as np

from scripts import fair_test as exam
from scripts.compare_models import base_model, setpoint_of
from thermal_drift_twin import figures, images
from thermal_drift_twin import scan as sc
from thermal_drift_twin.instrument import DriftModel, hidden_instrument, textbook_twin
from thermal_drift_twin.paths import CONFIG, CONFIG_FILE, RESULTS, ROOT
from thermal_drift_twin.rivals import Record
from thermal_drift_twin.thermal import HeatingProgramme, ThermalNetwork

OUT = RESULTS
SCAN_S = CONFIG["scan"]["pixels"] / CONFIG["scan"]["line_rate_Hz"]
NUMBER_OF_INSTRUMENTS = 10
VELOCITY_WINDOW_S = 120  # history used by the constant-velocity comparison


def rms(values):
    return np.sqrt(np.mean(np.square(values), axis=0))


def fit_one_instrument(config, setup, seed):
    """Make a stand-in instrument, scan it during the setup programme only, and fit the twin to the drift in the scans.

    The same method as the blind test and the README: one reference image in equilibrium, back-to-back scans while
    the setup programme runs, the drift read from strips of 16 lines, and the twin fitted to that drift. Returns the
    instrument, the fitted twin as a DriftModel (so it runs any programme like the instrument) and the random stream.
    """
    rng = np.random.default_rng(seed)
    instrument = hidden_instrument(config, rng)
    plan = (setup.rise_K, setup.heating_rate_K_per_min, setup.hold_min, setup.cooling_rate_K_per_min, setup.rest_min)
    t, setpoint = setpoint_of([plan])
    recorded = instrument.run_setpoint(t, setpoint)
    _, readings = instrument.read_sensors(recorded, rng)
    take = lambda x, y, time, drift: sc_record(x, y, time, drift, rng, config)
    wide = np.meshgrid(exam.REFERENCE_AXIS, exam.REFERENCE_AXIS)
    reference = take(*wide, 0 * wide[0], lambda when: np.zeros((*np.shape(when), 3)))
    x, y, time = images.raster(config["scan"])
    moved = exam.at_times(t, recorded["displacement_nm"])
    scans = [(x, y, time + s, take(x, y, time + s, moved)) for s in np.arange(int(t[-1] // exam.SCAN_S)) * exam.SCAN_S]
    seen_t, seen, _ = images.drift_from_images(images.Reference(exam.REFERENCE_AXIS, reference), scans)
    model = replace(base_model(), track_error_nm=exam.IMAGE_ERROR_NM, use_sensors=False)
    fitted = model.fitted(Record(t, setpoint, readings, seen_t.astype(int), seen))
    network = ThermalNetwork(dict(fitted.capacity), dict(fitted.links), fitted.loss)
    return instrument, DriftModel(network, fitted.drift, config), rng


def sc_record(x, y, time, drift, rng, config):
    """A scan of the real AFM surface (data/afm/), the same surface as in the blind tests."""
    return images.record(exam.surface_height, x, y, time, drift, rng, config["scan"]["height_noise_nm"])


def prediction_errors(instrument, twins, programme):
    truth = instrument.run(programme)["displacement_nm"]
    errors = {
        name: rms(twin.run(programme)["displacement_nm"] - truth).round(1).tolist() for name, twin in twins.items()
    }
    return {"peak_drift_nm": np.abs(truth).max(0).round(1).tolist()} | {
        f"rms_error_nm_{k}": v for k, v in errors.items()
    }


def constant_velocity(t, displacement, start_s, pixel_time):
    """The simple alternative: assume the sample keeps moving as it did just before the scan (noise-free history)."""
    past = [np.interp(start_s - ago, t, d) for d in displacement.T for ago in (VELOCITY_WINDOW_S, 0)]
    velocity = (np.array(past[1::2]) - np.array(past[::2])) / VELOCITY_WINDOW_S
    return pixel_time[..., None] * velocity


def scan_study(config, truth, predicted, rng):
    """Image the surface at each chosen moment: uncorrected, and steered by the twin."""
    scan, rows = config["scan"], {}
    x, y, pixel_time = sc.raster(scan)
    reference = sc.surface_height(x, y)
    for name, minute in scan["start_min"].items():
        inside = lambda d: sc.displacement_during_scan(truth["t"], d, 60 * minute, pixel_time)
        moved, forecast = inside(truth["displacement_nm"]), inside(predicted["displacement_nm"])
        simple = constant_velocity(truth["t"], truth["displacement_nm"], 60 * minute, pixel_time)
        raw = sc.image(x, y, moved, rng, scan["height_noise_nm"])
        steered = sc.compensated_scan(scan, moved, forecast, rng)
        wide_x, wide_y, repaired = sc.undistort(scan, raw, forecast)
        measured = np.isfinite(repaired)
        wanted = (np.abs(wide_x - scan["size_nm"] / 2) < scan["size_nm"] / 2) & (
            np.abs(wide_y - scan["size_nm"] / 2) < scan["size_nm"] / 2
        )
        left_over = np.where(measured, repaired - sc.surface_height(wide_x, wide_y), np.nan)
        left_over = (left_over - np.nanmedian(left_over, axis=1, keepdims=True))[measured]
        shape_error = lambda h: float(rms((sc.level_lines(h) - sc.level_lines(reference)).ravel()))
        rows[name] = dict(
            minute=minute,
            raw=raw,
            steered=steered,
            repaired=repaired,
            numbers=dict(
                drift_over_scan_nm=moved[-1, -1].round(1).tolist(),
                rms_position_error_nm=dict(
                    uncorrected=rms(moved.reshape(-1, 3)).round(1).tolist(),
                    constant_velocity=rms((moved - simple).reshape(-1, 3)).round(1).tolist(),
                    twin=rms((moved - forecast).reshape(-1, 3)).round(1).tolist(),
                ),
                repaired_afterwards=dict(
                    levelled_image_error_nm=round(float(rms(left_over)), 2),
                    share_of_wanted_area_measured=round(float((measured & wanted).sum() / wanted.sum()), 3),
                ),
                levelled_image_error_nm=dict(
                    uncorrected=round(shape_error(raw), 2), twin=round(shape_error(steered), 2)
                ),
            ),
        )
    return reference, rows


def waiting_time_sweep(config, twin):
    """Drift during one scan against the time waited after the stage reaches its plateau."""
    sweep, scan = config["sweep"], config["scan"]
    scan_s = scan["pixels"] / scan["line_rate_Hz"]
    curves = {}
    for rate in sweep["heating_rates_K_per_min"]:
        programme = HeatingProgramme(config["programmes"]["setup"]["rise_K"], rate, sweep["hold_min"], 4.0, 0.0)
        result, plateau = twin.run(programme), programme.corner_times_s()[1]
        wait = np.arange(0, 60 * sweep["hold_min"] - scan_s, 60)
        at = lambda when: np.array([np.interp(when, result["t"], d) for d in result["displacement_nm"].T]).T
        change = np.abs(at(plateau + wait + scan_s) - at(plateau + wait))
        sideways = np.hypot(change[:, 0], change[:, 1])
        too_much = np.flatnonzero(sideways > sweep["drift_limit_nm_per_scan"])
        curves[rate] = dict(
            wait_min=wait / 60,
            sideways_nm=sideways,
            height_nm=change[:, 2],
            wait_needed_min=float(wait[too_much[-1]] / 60 + 1) if len(too_much) else 0.0,
        )
    return curves


def image_after_heating(config, twin, rate, wait_min):
    """One noise-free scan after a 40 K rise at this rate, started this long after the stage reaches its plateau."""
    x, y, pixel_time = sc.raster(config["scan"])
    programme = HeatingProgramme(config["programmes"]["setup"]["rise_K"], rate, 60.0, 4.0, 60.0)
    result, plateau = twin.run(programme), programme.corner_times_s()[1]
    moved = sc.displacement_during_scan(result["t"], result["displacement_nm"], plateau + 60 * wait_min, pixel_time)
    dx, dy, dz = moved[-1, -1]
    return dict(moved=moved, image=sc.image(x, y, moved), sideways_nm=float(np.hypot(dx, dy)), height_nm=float(abs(dz)))


def heating_plans_corrected(instrument, twin, wait_min):
    """The three heating plans on the stand-in instrument: drift during the scan, before and after the twin corrects it.

    Returns, per plan, the true movement during one scan started at the plateau (plus the wait), and what is left when
    the twin's forecast is subtracted (steering or repair), sideways and z, in nm.
    """
    out = {}
    for name, rate, wait in (("fast", 20.0, 0), ("slow", 2.0, 0), ("fast, then wait", 20.0, wait_min)):
        programme = HeatingProgramme(40.0, rate, 60.0, 4.0, 60.0)
        true, guess = instrument.run(programme), twin.run(programme)
        start = programme.corner_times_s()[1] + 60 * wait
        moved = lambda result: np.array(
            [
                np.interp(start + SCAN_S, result["t"], d) - np.interp(start, result["t"], d)
                for d in result["displacement_nm"].T
            ]
        )
        actual, left = moved(true), moved(true) - moved(guess)
        out[name] = dict(
            uncorrected=[round(float(np.hypot(*actual[:2])), 1), round(float(abs(actual[2])), 1)],
            corrected=[round(float(np.hypot(*left[:2])), 2), round(float(abs(left[2])), 2)],
        )
    return out


def heating_plans(config, twin, wait_min):
    """Same temperature rise, three ways: what speed and hold time do to the image."""
    return [
        ("Heat fast, scan at once", "20 °C per minute", image_after_heating(config, twin, 20.0, 0)),
        ("Heat slowly, scan at once", "2 °C per minute", image_after_heating(config, twin, 2.0, 0)),
        (
            "Heat fast, then hold",
            f"20 °C per minute, wait {wait_min:.0f} min",
            image_after_heating(config, twin, 20.0, wait_min),
        ),
    ]


def hold_duration_effect(config, twin):
    """Same ramp, different hold: drift over one scan that starts when cooling starts."""
    base, scan_s = config["programmes"]["setup"], config["scan"]["pixels"] / config["scan"]["line_rate_Hz"]
    out = {}
    for hold in (5, 15, 30, 60, 120):
        programme = HeatingProgramme(**(base | {"hold_min": hold}))
        result, start = twin.run(programme), programme.corner_times_s()[2]
        at = lambda when: np.array([np.interp(when, result["t"], d) for d in result["displacement_nm"].T])
        out[hold] = (at(start + scan_s) - at(start)).round(1).tolist()
    return out


def parameter_sensitivity(config, twin, programme):
    """Raise each thermal parameter by 25 % and see how much the height drift changes (rms over the programme)."""
    before, effects = twin.run(programme)["displacement_nm"], {}
    drift = dict(zip(twin.network.bodies, twin.drift))
    for group in ("heat_capacity", "conductance"):
        for name in getattr(twin.network, group):
            parts = {g: dict(getattr(twin.network, g)) for g in ("heat_capacity", "conductance")}
            parts[group][name] *= 1.25
            after = DriftModel(ThermalNetwork(**parts), drift, config).run(programme)["displacement_nm"]
            label = f"{name} heat capacity" if group == "heat_capacity" else f"{name.replace('-', ' to ')} link"
            effects[label.replace("_", " ")] = rms(after - before).round(1).tolist()
    return effects


def repeated_cycles(twin, programme, cycles=3):
    """Run the same cycle back to back. Returns drift [cycle, time, xyz] relative to each cycle's start."""
    length = round(programme.corner_times_s()[-1])
    t = np.arange(cycles * length + 1)
    d = twin.run_setpoint(t, programme.setpoint(t % length))["displacement_nm"]
    return np.stack([d[i * length : (i + 1) * length] - d[i * length] for i in range(cycles)])


def run_record(config):
    """Enough to tell later exactly what produced these results."""
    files = sorted(
        [
            CONFIG_FILE,
            ROOT / "scripts" / "run.py",
            ROOT / "uv.lock",
            *(ROOT / "src" / "thermal_drift_twin").glob("*.py"),
        ]
    )
    return dict(
        version=config["run"]["version"],
        when_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        seed=config["run"]["seed"],
        python=platform.python_version(),
        machine=platform.machine(),
        system=platform.system(),
        packages={p: version(p) for p in ("numpy", "scipy", "matplotlib")},
        sha256={str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    )


def main():
    config = CONFIG
    programmes = {name: HeatingProgramme(**p) for name, p in config["programmes"].items()}
    OUT.mkdir(exist_ok=True)

    instrument, twin, rng = fit_one_instrument(config, programmes["setup"], config["run"]["seed"])
    twins = dict(textbook=textbook_twin(config), fitted=twin)
    truth = {name: instrument.run(p) for name, p in programmes.items()}
    predicted = {name: twin.run(p) for name, p in programmes.items()}
    readings = {name: instrument.read_sensors(result, rng) for name, result in truth.items()}
    reference, scans = scan_study(config, truth["held_out"], predicted["held_out"], rng)
    sweep = waiting_time_sweep(config, twin)
    cycles = {
        who: repeated_cycles(m, programmes["setup"]) for who, m in (("stand-in instrument", instrument), ("twin", twin))
    }
    plans = heating_plans(config, twin, sweep[20.0]["wait_needed_min"])
    sensitivity = parameter_sensitivity(config, twin, programmes["held_out"])

    others = []
    for i in range(1, NUMBER_OF_INSTRUMENTS):
        other, fitted, _ = fit_one_instrument(config, programmes["setup"], config["run"]["seed"] + i)
        others.append(prediction_errors(other, dict(textbook=twins["textbook"], fitted=fitted), programmes["held_out"]))
    main_errors = {name: prediction_errors(instrument, twins, p) for name, p in programmes.items()}
    peaks = {
        who: dict(zip(m.network.bodies, m.run(programmes["held_out"])["temperatures"].max(0).round(1).tolist()))
        for who, m in (("instrument", instrument), ("twin", twin))
    }
    share = [np.array(e["rms_error_nm_fitted"]) / e["peak_drift_nm"] for e in [main_errors["held_out"], *others]]

    numbers = dict(
        prediction=main_errors,
        peak_temperature_rise_held_out_K=peaks,
        held_out_error_as_share_of_peak=dict(
            instruments=NUMBER_OF_INSTRUMENTS,
            median_xyz=np.median(share, 0).round(4).tolist(),
            worst_xyz=np.max(share, 0).round(4).tolist(),
        ),
        other_instruments_held_out=others,
        scans={name: row["numbers"] for name, row in scans.items()},
        minutes_to_wait_for_sideways_drift_below_limit={str(k): v["wait_needed_min"] for k, v in sweep.items()},
        drift_over_one_scan_started_at_cooling_by_hold_min=hold_duration_effect(config, twin),
        heating_plans_on_the_stand_in_sideways_z_nm=heating_plans_corrected(
            instrument, twin, sweep[20.0]["wait_needed_min"]
        ),
        drift_over_one_scan_by_heating_plan_nm={
            f"{name} ({detail})": dict(sideways=round(r["sideways_nm"], 1), height=round(r["height_nm"], 1))
            for name, detail, r in plans
        },
        repeat_cycle_difference_nm={
            f"{who}, cycle {i + 1} against 1": np.abs(c[i] - c[0]).max(0).round(1).tolist()
            for who, c in cycles.items()
            for i in (1, 2)
        },
        repeat_cycle_twin_error_rms_xyz_nm={
            f"cycle {i + 1}": rms(cycles["twin"][i] - cycles["stand-in instrument"][i]).round(1).tolist()
            for i in range(3)
        },
        effect_of_25_percent_change_rms_xyz_nm=sensitivity,
    )
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=2))
    (OUT / "run_record.json").write_text(json.dumps(run_record(config), indent=2))

    figures.thermal_response(OUT / "1_thermal_response.png", config, twin, programmes, readings, predicted, truth)
    figures.scans(OUT / "2_scans.png", config, reference, scans)
    figures.height_profile(OUT / "3_height_profile.png", config, reference, scans)
    figures.waiting_time(OUT / "4_waiting_time.png", config, sweep)
    figures.repeatability(OUT / "5_repeated_cycles.png", cycles)
    figures.sensitivity(OUT / "6_sensitivity.png", sensitivity)
    figures.repaired_images(OUT / "10_repaired_images.png", config, reference, scans)
    figures.heating_plans(OUT / "9_heating_plans.png", plans)
    print(json.dumps({k: v for k, v in numbers.items() if k != "other_instruments_held_out"}, indent=1))


if __name__ == "__main__":
    main()
