"""Fit the twin to one microscope from its images, then correct new images from their heating programme.

    uv run python -m scripts.machine demo                                 # simulated files, fit, correction, figure
    uv run python -m scripts.machine fit calibration.npz twin.json        # once per microscope
    uv run python -m scripts.machine fit --sensors calibration.npz twin.json  # also fit to measured thermometers
    uv run python -m scripts.machine fit --flexible calibration.npz twin.json  # with hidden bodies and connections
    uv run python -m scripts.machine correct twin.json new.npz fixed.npz  # for every later image

calibration.npz   reference [y, x] nm, reference_axis_nm, scans [scan, line, pixel] nm, scan_start_s [scan],
                  programme [rise K, heating K/min, hold min, cooling K/min, rest min],
                  optional sensors [time, 4] K above room, one row every [sensors] sample_every_s from time 0
new.npz           scans [1 or 2, line, pixel] nm: one image, or two with lines along x and then along y,
                  scan_start_s [1 or 2], programme (the one that was running)
fixed.npz         corrected [y, x] nm on a larger canvas (NaN where nothing was measured), drift_nm [scan, line, xyz]

Scan size, pixels and line rate are read from config/config.toml, [scan]. Line 0 is the bottom of the image.
Times count from the start of the heating programme. The reference must be taken in thermal equilibrium and cover
more than one scan, because the sample moves while it is heated. The surface itself must not change with temperature.
"""

import argparse

import numpy as np

from scripts import fair_test as exam
from scripts.compare_models import CONFIG, setpoint_of
from thermal_drift_twin import figures, images
from thermal_drift_twin.paths import RESULTS
from thermal_drift_twin.twin import Calibration, DriftTwin


def fit(calibration, machine_file, sensors=False, flexible=False):
    calibration = Calibration.load(calibration)
    twin = DriftTwin.textbook().calibrate(calibration, use_sensors=sensors, flexible=flexible)
    twin.save(machine_file)
    return twin, *twin.drift_from_images(calibration)


def load(machine_file):
    return DriftTwin.load(machine_file)


def correct(machine_file, new, fixed_file):
    data = np.load(new)
    corrected, lines, note = load(machine_file).correct(data["scans"], data["scan_start_s"], data["programme"])
    np.savez_compressed(fixed_file, corrected=corrected, drift_nm=lines)
    print(note)
    return corrected, lines


def demo(folder, seed=3, number=0):
    """Simulated files in the format above, so that the two commands can be tried without a microscope."""
    folder.mkdir(parents=True, exist_ok=True)
    instrument, plan, rng = exam.draw(seed, number, None)
    noise, length = CONFIG["scan"]["height_noise_nm"], exam.SCAN_S
    run = lambda p: (setpoint_of([p])[0], instrument.run_setpoint(*setpoint_of([p]))["displacement_nm"])
    take = lambda x, y, time, drift: images.record(exam.surface_height, x, y, time, drift, rng, noise).astype(
        np.float32
    )
    wide = np.meshgrid(exam.REFERENCE_AXIS, exam.REFERENCE_AXIS)
    t, moved = run(exam.SETUP)
    x, y, time = images.raster(CONFIG["scan"])
    starts = np.arange(int(t[-1] // length)) * length
    np.savez(
        folder / "calibration.npz",
        reference=take(*wide, 0 * wide[0], lambda when: np.zeros((*np.shape(when), 3))),
        reference_axis_nm=exam.REFERENCE_AXIS,
        scans=[take(x, y, time + s, exam.at_times(t, moved)) for s in starts],
        scan_start_s=starts,
        programme=exam.SETUP,
    )
    new_t, new_moved = run(plan)
    start = 60.0
    views = list(exam.pair_times(start))
    pair = np.array([take(vx, vy, when, exam.at_times(new_t, new_moved)) for vx, vy, when, _ in views])
    np.savez(folder / "new.npz", scans=pair, scan_start_s=[start, start + length], programme=plan)

    model, seen_t, seen = fit(folder / "calibration.npz", folder / "machine.json")
    corrected, _ = correct(folder / "machine.json", folder / "new.npz", folder / "fixed.npz")
    calibration = np.load(folder / "calibration.npz")
    picture = dict(
        reference=calibration["reference"],
        heated=calibration["scans"],
        seen=(seen_t, seen),
        true=(t, moved),
        new=(new_t, new_moved, model.drift(plan)[1]),
        plan=plan,
        pair=pair,
        corrected=corrected,
    )
    figures.machine_from_images(RESULTS / "13_machine_from_images.png", picture)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("demo", "fit", "correct"))
    parser.add_argument("files", nargs="*")
    parser.add_argument("--sensors", action="store_true", help="fit: also use the measured thermometer readings")
    parser.add_argument("--flexible", action="store_true", help="fit: hidden bodies on the links, weak hidden links")
    args = parser.parse_args()
    if args.command == "demo":
        demo(RESULTS / "machine_demo")
    elif args.command == "fit" and len(args.files) == 2:
        fit(*args.files, sensors=args.sensors, flexible=args.flexible)
    elif args.command == "correct" and len(args.files) == 3:
        correct(*args.files)
    else:
        parser.error("fit needs 2 files, correct needs 3")


if __name__ == "__main__":
    main()
