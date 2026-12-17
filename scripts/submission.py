"""Write the blind-exam predictions and scores as plain CSV files in reports/submissions/.

    uv run python -m scripts.submission

blind_test_predictions.csv: the locked forecast of the twin fitted to images, for each of the 60 hidden microscopes,
    one row every 4 s of its new heating programme: x, y, z drift in nm.
blind_test_scores.csv: one row per microscope: its kind, heating programme, the drift each method missed in one
    256 s scan (root mean square over scans started every minute) and the bend left inside the scan, sideways and z, nm.
Both come from the headline test, seed 20261220 (run once, locked at code version 2ab5837, before the line-offset fix).
The CSV files are copies: the checksum in reports/fair_test/seed_20261220/lock.txt is of predictions.npz.
"""

import csv
import json

import numpy as np

from scripts.fair_test import KEEP_EVERY_S
from thermal_drift_twin.paths import ROOT

EXAM = ROOT / "reports" / "fair_test" / "seed_20261220"  # the headline test: fresh seed, run once
OUT = ROOT / "reports" / "submissions"
PLAN = ["rise_K", "heating_K_per_min", "hold_min", "cooling_K_per_min", "rest_min"]


def main():
    OUT.mkdir(exist_ok=True)
    marks = json.loads((EXAM / "marks.json").read_text())
    predictions = np.load(EXAM / "predictions.npz")
    rows = marks["rows"]

    with open(OUT / "blind_test_predictions.csv", "w", newline="") as file:
        out = csv.writer(file)
        out.writerow(["microscope", "kind", *PLAN, "time_s", "x_nm", "y_nm", "z_nm"])
        for n, row in enumerate(rows):
            drift = predictions[f"{n}|model fitted to images"]
            for step, (x, y, z) in enumerate(drift):
                out.writerow([n, row["kind"], *row["plan"], step * KEEP_EVERY_S, f"{x:.2f}", f"{y:.2f}", f"{z:.2f}"])

    methods = list(rows[0]["sideways_height_nm"])
    scores = {"": "sideways_height_nm", "bend_": "levelled_sideways_height_nm"}
    with open(OUT / "blind_test_scores.csv", "w", newline="") as file:
        out = csv.writer(file)
        columns = [
            f"{prefix}{m.replace(' ', '_').replace(',', '')}_{axis}_nm"
            for prefix in scores
            for m in methods
            for axis in ("sideways", "z")
        ]
        out.writerow(["microscope", "kind", *PLAN, *columns])
        for n, row in enumerate(rows):
            values = [f"{v:.2f}" for key in scores.values() for m in methods for v in row[key][m]]
            out.writerow([n, row["kind"], *row["plan"], *values])
    print(f"wrote {OUT / 'blind_test_predictions.csv'} and {OUT / 'blind_test_scores.csv'}")


if __name__ == "__main__":
    main()
