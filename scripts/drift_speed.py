"""What constant and changing drift speed do to an image, and whether drift speed follows the heating rate.

uv run python -m scripts.drift_speed     # a few seconds; writes reports/12_drift_speed.png and drift_speed.json
"""

import json

import numpy as np

from scripts.run import OUT, fit_one_instrument
from thermal_drift_twin import figures
from thermal_drift_twin import scan as sc
from thermal_drift_twin.paths import CONFIG
from thermal_drift_twin.thermal import HeatingProgramme

RATES = (2.0, 5.0, 10.0, 20.0)  # K per min


def split_by_speed(moved, time):
    """How much of the sideways drift in one scan is constant speed, and how much is change of speed (rms, nm)."""
    design = np.stack([np.ones(time.size), time.ravel()], 1)
    sideways = moved[..., :2].reshape(-1, 2)
    left = sideways - design @ np.linalg.lstsq(design, sideways, rcond=None)[0]
    size = lambda v: float(np.sqrt(np.mean(np.sum((v - v.mean(0)) ** 2, 1))))
    return dict(all_nm=round(size(sideways), 1), left_after_constant_speed_nm=round(size(left), 1))


def speed_against_heating_rate(twin):
    """Drift speed for ramps of 60 K at different rates: 2 min after the start, and the highest speed reached."""
    rows = {}
    for rate in RATES:
        result = twin.run(HeatingProgramme(60.0, rate, 60.0, 4.0, 10.0))
        speed = np.gradient(result["displacement_nm"], result["t"], axis=0) * 60  # nm per min
        sideways = np.hypot(speed[:, 0], speed[:, 1])
        ramp_end = int(60 * 60 / rate)
        rows[rate] = dict(
            after_2_min=[round(float(v), 1) for v in (sideways[120], abs(speed[120, 2]))],
            at_end_of_ramp=[round(float(v), 1) for v in (sideways[ramp_end - 5], abs(speed[ramp_end - 5, 2]))],
            ten_min_into_hold=[round(float(v), 1) for v in (sideways[ramp_end + 600], abs(speed[ramp_end + 600, 2]))],
        )
    return rows


def main():
    scan = CONFIG["scan"]
    x, y, time = sc.raster(scan)
    share = time / time.max()
    flat = np.zeros_like(share)
    cases = {
        "no drift": (flat, flat, flat),
        "constant, along the lines:\nshear": (300 * share, flat, flat),
        "constant, across the lines:\nstretch": (flat, 300 * share, flat),
        "constant, in height:\ntilt": (flat, flat, 150 * share),
        "changing speed:\nbend": (300 * share**2.5, flat, flat),
    }
    images = {name: sc.image(x, y, np.stack(parts, -1)) for name, parts in cases.items()}

    setup = HeatingProgramme(**CONFIG["programmes"]["setup"])
    _, twin, _ = fit_one_instrument(CONFIG, setup, CONFIG["run"]["seed"])
    result = twin.run(HeatingProgramme(**CONFIG["programmes"]["held_out"]))
    moments = scan["start_min"] | {"across the end of heating": 3.5, "across the start of cooling": 18.5}
    scans = {
        name: split_by_speed(
            sc.displacement_during_scan(result["t"], result["displacement_nm"], 60 * minute, time), time
        )
        for name, minute in moments.items()
    }
    out = dict(sideways_drift_in_one_scan=scans, speed_nm_per_min_sideways_height=speed_against_heating_rate(twin))
    (OUT / "drift_speed.json").write_text(json.dumps(out, indent=1))
    figures.drift_speed(OUT / "12_drift_speed.png", images, result)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
