"""The digital twin as one class: calibrate it from images, save it, load it, predict, and correct images.

    from thermal_drift_twin.twin import Calibration, DriftTwin

    calibration = Calibration.load("calibration.npz")                 # or simulate one: scripts/fair_test.py
    twin = DriftTwin.textbook().calibrate(calibration)                 # fitted to the drift seen in the images
    twin.save("twin.json")
    twin = DriftTwin.load("twin.json")
    table = twin.predict(new_plan)                                      # pandas DataFrame, one row per 10 s

A heating programme is five numbers: rise K, heating K/min, hold min, cooling K/min, rest min.
Every setting is read from config/config.toml.
"""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import images
from .paths import CONFIG
from .rivals import HeatModel, Record, low_pass

FORMAT = "thermal-drift-twin parameters 1"


def heating(programme, step_s=1.0):
    """Times (s) and stage setpoint (K above room) for a programme of five numbers."""
    rise, rate, hold, cooling, rest = (float(v) for v in programme)
    corners = np.cumsum([0, 60 * rise / rate, 60 * hold, 60 * rise / cooling, 60 * rest])
    t = np.arange(0, corners[-1] + step_s / 2, step_s)
    t = t[: 10 * ((len(t) - 1) // 10) + 1]  # whole sensor intervals of 10 steps, as in the blind exam
    return t, np.interp(t, corners, [0, rise, rise, 0, 0])


def drift_at(t, drift_nm):
    """A function that gives the drift [..., xyz] at any time, from values at times t."""
    return lambda when: np.stack([np.interp(when, t, v) for v in np.asarray(drift_nm, float).T], -1)


@dataclass
class Calibration:
    """What one microscope gives you for calibration: one heating run, imaged from start to end.

    reference: an image [y, x] in nm taken in thermal equilibrium, larger than one scan (the sample moves when heated).
    scans: back-to-back scans [scan, line, pixel] in nm taken while the programme runs; scan_start_s: their start times.
    sensors: optional thermometer readings [time / 10 s, sensor] in K above room, only used if asked for.
    """

    programme: tuple
    reference: np.ndarray
    reference_axis_nm: np.ndarray
    scans: np.ndarray
    scan_start_s: np.ndarray
    sensors: np.ndarray | None = None

    def save(self, path):
        extra = {} if self.sensors is None else {"sensors": self.sensors}
        np.savez_compressed(
            path,
            programme=self.programme,
            reference=self.reference,
            reference_axis_nm=self.reference_axis_nm,
            scans=self.scans,
            scan_start_s=self.scan_start_s,
            **extra,
        )

    @classmethod
    def load(cls, path):
        data = np.load(path)
        sensors = data["sensors"] if "sensors" in data else None
        return cls(
            tuple(data["programme"]),
            data["reference"],
            data["reference_axis_nm"],
            data["scans"],
            data["scan_start_s"],
            sensors,
        )


class DriftTwin:
    """Six bodies that pass heat on, four thermometers on the holder, and the drift each warm body causes."""

    def __init__(self, model: HeatModel):
        self.model = model
        self.config = model.config

    # ------------------------------------------------------------ build, save, load
    @classmethod
    def textbook(cls, config=CONFIG):
        """The starting point: every value from config/config.toml, nothing fitted."""
        tw = config["twin"]
        drift = {k: np.array(v, float) for k, v in tw["drift_nm_per_K"].items()}
        model = HeatModel(
            dict(tw["heat_capacity_J_per_K"]),
            dict(tw["conductance_W_per_K"]),
            drift,
            config["sensors"]["mixture"],
            config,
        )
        return cls(model)

    def parameters(self):
        m = self.model
        return {
            "format": FORMAT,
            "heat_capacity_J_per_K": m.capacity,
            "conductance_W_per_K": {k: float(v) for k, v in m.links.items()},
            "drift_nm_per_K": {k: np.asarray(v, float).tolist() for k, v in m.drift.items()},
            "sensor_mixture": m.mixture,
            "stage_quadratic_loss_W_per_K2": float(m.loss),
            "flexible": bool(m.flexible),
            "flexible_extras": m.hidden_values(),  # hidden bodies on the links and weak hidden connections
            "flexible_extras_in_prior_units": [float(v) for v in m.extras],
        }

    def save(self, path):
        Path(path).write_text(json.dumps(self.parameters(), indent=1))

    @classmethod
    def load(cls, path, config=CONFIG):
        p = json.loads(Path(path).read_text())
        if p.get("format") != FORMAT:
            raise ValueError(f"{path} is not a saved twin ({FORMAT})")
        drift = {k: np.array(v, float) for k, v in p["drift_nm_per_K"].items()}
        model = HeatModel(
            p["heat_capacity_J_per_K"],
            p["conductance_W_per_K"],
            drift,
            p["sensor_mixture"],
            config,
            loss=p["stage_quadratic_loss_W_per_K2"],
            flexible=p.get("flexible", False),
            extras=tuple(p.get("flexible_extras_in_prior_units", ())),
        )
        return cls(model)

    # ------------------------------------------------------------ calibrate
    def drift_from_images(self, calibration: Calibration):
        """Match strips of 16 lines of every scan to the reference. Returns times (s) and drift [strip, xyz] nm."""
        x, y, time = images.raster(self.config["scan"])
        scans = [(x, y, time + s, h) for s, h in zip(calibration.scan_start_s, calibration.scans)]
        reference = images.Reference(calibration.reference_axis_nm, calibration.reference)
        seen_t, seen, _ = images.drift_from_images(reference, scans)
        return seen_t, seen

    def calibrate(self, calibration: Calibration, use_images=True, use_sensors=False, flexible=False):
        """Fit the nine heat links and the drift per kelvin of each body. Returns a new, fitted twin.

        use_images: the drift read from the images (the method of this work).
        use_sensors: also fit the heat links to measured holder-thermometer readings (calibration.sensors, one row per
            [sensors] sample_every_s, K above room). Thermometers see temperature only, never displacement, so the
            drift per kelvin always comes from the images; with both, the links answer to the thermometers and the
            images together.
        flexible: add a hidden body (own heat capacity and extra resistance) on each of the nine links and a weak
            hidden connection between every pair of parts that has none, all fitted with a penalty towards no effect
            ([calibration.flexible] in config/config.toml), for layouts that differ from the textbook one.
        """
        if not use_images:
            raise ValueError("the drift per kelvin needs displacement, which only the images give: keep use_images")
        if use_sensors and calibration.sensors is None:
            raise ValueError("this calibration has no sensor readings")
        t, setpoint = heating(calibration.programme)
        seen_t, seen = self.drift_from_images(calibration)
        sensors = calibration.sensors if calibration.sensors is not None else np.zeros((len(t[::10]), 4))
        record = Record(t, setpoint, sensors, seen_t.astype(int), seen)
        image_error = tuple(self.config["calibration"]["image_error_nm"]) if use_images else None
        options = replace(self.model, track_error_nm=image_error, use_sensors=use_sensors, flexible=flexible)
        return DriftTwin(options.fitted(record))

    # ------------------------------------------------------------ predict
    def predict(self, programme, every_s=10.0):
        """Everything the twin predicts for a heating programme, as a table with one row per `every_s` seconds."""
        import pandas as pd  # only here, so that the video environment does not need pandas

        m, s = self.model, self.config["sensors"]
        t, setpoint = heating(programme)
        T = m.run(t, setpoint)
        felt = low_pass(T @ m.sensor_matrix().T, s["lag_s"], t[1] - t[0])
        drift = T @ np.array(list(m.drift.values()))
        bending = self.config["cantilever"]["bending_nm_per_K"] * T[:, list(m.capacity).index("tip_mount")]
        columns = {"time_s": t, "setpoint_K": setpoint}
        columns |= {f"{body}_K": T[:, i] for i, body in enumerate(m.capacity)}
        columns |= {f"{name}_K": felt[:, i] for i, name in enumerate(s["names"])}
        columns |= {"drift_x_nm": drift[:, 0], "drift_y_nm": drift[:, 1], "drift_z_nm": drift[:, 2]}
        columns["cantilever_bending_nm"] = bending
        keep = slice(None, None, max(1, round(every_s / (t[1] - t[0]))))
        return pd.DataFrame({k: np.asarray(v)[keep] for k, v in columns.items()})

    def drift(self, programme):
        """Drift [time, xyz] in nm at every second of the programme, and its times."""
        t, setpoint = heating(programme)
        return t, self.model.predict(t, setpoint)

    # ------------------------------------------------------------ correct images
    def correct(self, scans, scan_start_s, programme):
        """Put every pixel back where the tip really was, from the forecast.

        scans: one image [line, pixel], or two in a row (lines along x, then along y). With two, their own match
        refines the forecast if they then agree within [calibration] trust_nm. Returns the corrected image on a larger
        canvas (NaN where nothing was measured), the drift used [scan, line, xyz], and a note.
        """
        scan = self.config["scan"]
        forecast = drift_at(*self.drift(programme))
        views = [
            (np.asarray(h, float), images.raster(scan, way)[2] + start, way)
            for h, start, way in zip(scans, scan_start_s, "xy")
        ]
        drifts, note = [forecast] * len(views), "corrected with the forecast"
        if len(views) == 2:
            better, (before, after) = images.agree(scan, views, drifts)
            note += f"; the two directions differ by {before:.2f} nm before and {after:.2f} nm after matching"
            if after < self.config["calibration"]["trust_nm"]:
                drifts, note = better, note + ", so the matching is used"
            else:
                note += ", so only the forecast is used"
        corrected = images.merge(scan, views, drifts)
        lines = np.array([d(time[:, 0]) for d, (_, time, _) in zip(drifts, views)])
        return corrected, lines, note
