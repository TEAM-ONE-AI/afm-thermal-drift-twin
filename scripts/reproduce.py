"""Every number quoted in the video, the README and the report, read from the results, with a check that it holds.

    uv run python -m scripts.reproduce   # prints the table and fails if a quoted number no longer matches

The results come from scripts/run.py (reports/numbers.json), scripts/fair_test.py (reports/fair_test/*/marks.json)
and scripts/exam_summary.py (reports/exam_summary.json). Three blind tests: the headline test (fresh seed 20261220),
the harder test (seed 20261221) and the development test (seed 20261218, re-run after a fix).
"""

import json
import sys
from pathlib import Path

import numpy as np

from thermal_drift_twin.paths import RESULTS

OURS = "model fitted to images"
TESTS = {
    "fresh": "seed_20261220",
    "hard": "hard_seed_20261221",
    "development": "seed_20261218",
    "thermometers": "seed_20261222",
    "thermometers, hard": "hard_seed_20261223",
    "flexible": "seed_20261224",
    "flexible, hard": "hard_seed_20261225",
    "fixed": "seed_20261226",
    "fixed, hard": "hard_seed_20261227",
}
SCORES = ("z", "sideways", "z, levelled", "sideways, levelled")
METHODS = {
    "no correction": "no correction",
    "constant speed": "constant speed",
    "live thermometers": "live sensors",
    "no physics": "no physics, fitted to images",
    "twin, thermometers": "model fitted to sensors",
    "twin, images and thermometers": "model fitted to images and sensors",
    "flexible twin": "flexible model fitted to images",
    "twin, images": OURS,
}

# what the video, the README and the report say, and how many decimals they show
QUOTED = {
    # headline: fresh seed, medians of 60 (nm)
    "fresh, twin, images, z": (2.6, 1),
    "fresh, twin, images, sideways": (0.55, 2),
    "fresh, twin, images, z, levelled": (0.59, 2),
    "fresh, twin, images, sideways, levelled": (0.14, 2),
    "fresh, constant speed, z": (353, 0),
    "fresh, constant speed, sideways": (58, 0),
    "fresh, no correction, z": (422, 0),
    "fresh, no correction, sideways": (67, 0),
    "fresh, no correction, z, levelled": (22, 0),
    "fresh, live thermometers, z": (19, 0),
    "fresh, no physics, z": (90, 0),
    "fresh, twin, thermometers, z": (15, 0),
    "fresh, twin, images, z, interval low": (2.0, 1),
    "fresh, twin, images, z, interval high": (3.7, 1),
    "fresh, twin, images, z, worst": (117, 0),
    "fresh, live thermometers, z, worst": (60, 0),
    "fresh, twin, images, z, wired at random": (6.7, 1),
    "fresh, better than constant speed (of 60)": (60, 0),
    "fresh, better than live thermometers (of 60)": (57, 0),
    "fresh, better than twin, thermometers (of 60)": (58, 0),
    "fresh, better than no physics (of 60)": (59, 0),
    "fresh, two directions agree, with forecast (of 60)": (49, 0),
    "fresh, two directions agree, without forecast (of 60)": (20, 0),
    # the harder test
    "hard, twin, images, z": (7.4, 1),
    "hard, twin, images, sideways": (2.5, 1),
    "hard, twin, images, z, levelled": (1.1, 1),
    "hard, twin, images, sideways, levelled": (0.46, 2),
    "hard, constant speed, z": (287, 0),
    "hard, constant speed, sideways": (72, 0),
    "hard, no correction, z, levelled": (18, 0),
    "hard, no physics, z": (114, 0),
    "hard, twin, images, sideways, worst": (1177, 0),
    # the development test
    "development, twin, images, z": (2.0, 1),
    "development, twin, images, sideways": (0.44, 2),
    "development, constant speed, z": (318, 0),
    # images alone against images and measured thermometers (two more tests)
    "thermometers, twin, images, z": (2.1, 1),
    "thermometers, twin, images and thermometers, z": (3.5, 1),
    "thermometers, hard, twin, images, z": (6.9, 1),
    "thermometers, hard, twin, images and thermometers, z": (9.6, 1),
    # the plain against the flexible twin (two more tests)
    "flexible, twin, images, z": (2.3, 1),
    "flexible, twin, images, sideways": (0.53, 2),
    "flexible, flexible twin, z": (2.2, 1),
    "flexible, flexible twin, sideways": (0.44, 2),
    "flexible, hard, twin, images, z": (5.9, 1),
    "flexible, hard, twin, images, sideways": (2.75, 2),
    "flexible, hard, flexible twin, z": (4.85, 2),
    "flexible, hard, flexible twin, sideways": (2.5, 1),
    "hard, failed sideways over 50 nm (of 60)": (4, 0),
    "thermometers, hard, failed sideways over 50 nm (of 60)": (7, 0),
    "thermometers, hard, twin, images, sideways, worst": (9230, 0),
    "fresh, twin, images, sideways, worst": (21, 0),
    # after the fix for line offsets (two more tests)
    "fixed, twin, images, z": (2.0, 1),
    "fixed, twin, images, sideways": (0.60, 2),
    "fixed, failed sideways over 50 nm (of 60)": (1, 0),
    "fixed, twin, images, sideways, worst": (53, 0),
    "fixed, hard, twin, images, z": (6.4, 1),
    "fixed, hard, twin, images, sideways": (2.4, 1),
    "fixed, hard, failed sideways over 50 nm (of 60)": (0, 0),
    "fixed, hard, twin, images, sideways, worst": (23, 0),
    # the task figures (scripts/run.py)
    "held-out programme, twin error rms x (nm)": (0.3, 1),
    "held-out programme, twin error rms y (nm)": (0.5, 1),
    "held-out programme, twin error rms z (nm)": (3.2, 1),
    "z drift in one scan, heat fast, scan at once (nm)": (840, 0),
    "z drift in one scan, heat slowly, scan at once (nm)": (268, 0),
    "share of z drift removed by heating 10 times slower": (0.68, 2),
    "minutes to hold after heating at 20 K/min": (41, 0),
    "z drift in one scan, heat fast, then hold (nm)": (19, 0),
    "repeated cycles, worst twin error rms z (nm)": (4.7, 1),
    "stage to holder link +25 %, z change rms (nm)": (139, 0),
    "heating fast, uncorrected z (nm)": (864, 0),
    "heating fast, uncorrected sideways (nm)": (60, 0),
    "heating fast, corrected z (nm)": (23, 0),
    "heating fast, corrected sideways (nm)": (3.1, 1),
}


def read(results=RESULTS):
    results = Path(results)
    numbers = json.loads((results / "numbers.json").read_text())
    summary = json.loads((results / "exam_summary.json").read_text())
    found = {}
    for test, folder in TESTS.items():
        for short, method in METHODS.items():
            if method not in summary[folder][SCORES[0]]:
                continue  # the method was added after this test was run
            for score in SCORES:
                median, low, high = summary[folder][score][method]
                found[f"{test}, {short}, {score}"] = median
                found[f"{test}, {short}, {score}, interval low"] = low
                found[f"{test}, {short}, {score}, interval high"] = high
        marks = json.loads((results / "fair_test" / folder / "marks.json").read_text())
        rows, every = marks["rows"], marks["summary"]["all"]
        for short, method in METHODS.items():
            if method not in rows[0]["sideways_height_nm"]:
                continue
            for axis, score in enumerate(("sideways", "z")):
                found[f"{test}, {short}, {score}, worst"] = max(r["sideways_height_nm"][method][axis] for r in rows)
                found[f"{test}, {short}, {score}, wired at random"] = marks["summary"]["wired at random"]["one_scan"][
                    method
                ]["median"][axis]
            if method != OURS:
                found[f"{test}, better than {short} (of 60)"] = every["our_height_better_than"][method]
        found[f"{test}, failed sideways over 50 nm (of 60)"] = summary[folder]["failures_and_pairs"][
            "failed_sideways_over_50_nm"
        ]
        found[f"{test}, two directions agree, with forecast (of 60)"] = every["two_directions_agree"]["model"]
        found[f"{test}, two directions agree, without forecast (of 60)"] = every["two_directions_agree"]["no model"]
    held_out = numbers["prediction"]["held_out"]["rms_error_nm_fitted"]
    fast, slow, hold = (p["height"] for p in numbers["drift_over_one_scan_by_heating_plan_nm"].values())
    found |= {
        "held-out programme, twin error rms x (nm)": held_out[0],
        "held-out programme, twin error rms y (nm)": held_out[1],
        "held-out programme, twin error rms z (nm)": held_out[2],
        "z drift in one scan, heat fast, scan at once (nm)": fast,
        "z drift in one scan, heat slowly, scan at once (nm)": slow,
        "share of z drift removed by heating 10 times slower": 1 - slow / fast,
        "minutes to hold after heating at 20 K/min": numbers["minutes_to_wait_for_sideways_drift_below_limit"]["20.0"],
        "z drift in one scan, heat fast, then hold (nm)": hold,
        "heating fast, uncorrected z (nm)": numbers["heating_plans_on_the_stand_in_sideways_z_nm"]["fast"][
            "uncorrected"
        ][1],
        "heating fast, uncorrected sideways (nm)": numbers["heating_plans_on_the_stand_in_sideways_z_nm"]["fast"][
            "uncorrected"
        ][0],
        "heating fast, corrected z (nm)": numbers["heating_plans_on_the_stand_in_sideways_z_nm"]["fast"]["corrected"][
            1
        ],
        "heating fast, corrected sideways (nm)": numbers["heating_plans_on_the_stand_in_sideways_z_nm"]["fast"][
            "corrected"
        ][0],
        "repeated cycles, worst twin error rms z (nm)": max(
            v[2] for v in numbers["repeat_cycle_twin_error_rms_xyz_nm"].values()
        ),
        "stage to holder link +25 %, z change rms (nm)": numbers["effect_of_25_percent_change_rms_xyz_nm"][
            "stage to holder link"
        ][2],
    }
    return found


def check(results=RESULTS):
    """A table of quoted and computed values. Raises AssertionError if any quoted number no longer holds."""
    found, rows = read(results), []
    for name, (quoted, decimals) in QUOTED.items():
        value = float(np.asarray(found[name]))
        rows.append((name, quoted, round(value, 2), round(value, decimals) == quoted))
    wrong = [r for r in rows if not r[3]]
    assert not wrong, f"quoted numbers that no longer hold: {wrong}"
    return rows


if __name__ == "__main__":
    try:
        for name, quoted, value, ok in check():
            print(f"{'ok  ' if ok else 'FAIL'} {name}: quoted {quoted}, computed {value}")
    except AssertionError as error:
        sys.exit(str(error))
