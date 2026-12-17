"""Medians of every blind test, with 95 % bootstrap intervals, in one table.

    uv run python -m scripts.exam_summary

Reads reports/fair_test/*/marks.json (written by scripts/fair_test.py) and writes reports/exam_summary.json and
reports/exam_summary.md. The interval resamples the 60 microscopes of one test with replacement (2000 times, fixed
seed) and takes the 2.5th and 97.5th percentile of the median.
"""

import json

import numpy as np

from thermal_drift_twin.paths import RESULTS

SCORES = {
    "z": ("sideways_height_nm", 1),
    "sideways": ("sideways_height_nm", 0),
    "z, levelled": ("levelled_sideways_height_nm", 1),
    "sideways, levelled": ("levelled_sideways_height_nm", 0),
}
RESAMPLES = 2000


def median_with_interval(values, rng):
    values = np.asarray(values, float)
    picks = rng.integers(0, len(values), (RESAMPLES, len(values)))
    low, high = np.percentile(np.median(values[picks], 1), [2.5, 97.5])
    return [round(float(np.median(values)), 2), round(float(low), 2), round(float(high), 2)]


def summarise(marks):
    rows, rng = marks["rows"], np.random.default_rng(0)
    out = {}
    for score, (key, axis) in SCORES.items():
        if key not in rows[0]:
            continue
        out[score] = {m: median_with_interval([r[key][m][axis] for r in rows], rng) for m in rows[0][key]}
    return out


OURS = "model fitted to images"
FAILED_SIDEWAYS_NM = 50  # a forecast that misses more than this sideways in one scan counts as failed (about 6 pixels)


def failures_and_pairs(marks):
    """How often ours failed, its worst case, and how each other twin compares with it on the same microscopes."""
    rows = marks["rows"]
    mine = np.array([r["sideways_height_nm"][OURS] for r in rows])
    out = {
        "failed_sideways_over_50_nm": int((mine[:, 0] > FAILED_SIDEWAYS_NM).sum()),
        "worst_sideways_nm": round(float(mine[:, 0].max()), 1),
        "worst_z_nm": round(float(mine[:, 1].max()), 1),
    }
    for other in ("flexible model fitted to images", "model fitted to images and sensors"):
        if other in rows[0]["sideways_height_nm"]:
            theirs = np.array([r["sideways_height_nm"][other] for r in rows])
            out[other] = {
                "better_than_ours_sideways": int((theirs[:, 0] < mine[:, 0]).sum()),
                "better_than_ours_z": int((theirs[:, 1] < mine[:, 1]).sum()),
                "worst_sideways_nm": round(float(theirs[:, 0].max()), 1),
                "worst_z_nm": round(float(theirs[:, 1].max()), 1),
            }
    return out


def main():
    tests = {}
    for path in sorted((RESULTS / "fair_test").glob("*/marks.json")):
        marks = json.loads(path.read_text())
        tests[path.parent.name] = summarise(marks) | {"failures_and_pairs": failures_and_pairs(marks)}
    (RESULTS / "exam_summary.json").write_text(json.dumps(tests, indent=1))
    lines = ["# Blind tests: median drift missed in one scan, nm, with 95 % bootstrap interval", ""]
    for test, scores in tests.items():
        extra = scores.pop("failures_and_pairs")
        lines += [f"## {test}", "", "| Method | " + " | ".join(scores) + " |", "| --- |" + " ---: |" * len(scores)]
        methods = next(iter(scores.values()))
        for m in methods:
            cells = [f"{s[m][0]:g} ({s[m][1]:g}–{s[m][2]:g})" for s in scores.values()]
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines += ["", f"Failures and pairs: `{json.dumps(extra)}`", ""]
        scores["failures_and_pairs"] = extra
    (RESULTS / "exam_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
