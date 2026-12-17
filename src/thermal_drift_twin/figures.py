"""All plots. Colours follow one fixed order; every line is also named in words."""

import sys

import matplotlib

if "ipykernel" not in sys.modules:  # scripts only save files; a notebook keeps its own backend
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .scan import level_lines, remove_slope

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
COLOURS = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]
INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": "#c2c2c2",
        "axes.labelcolor": SOFT,
        "text.color": INK,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2,
        "axes.titlelocation": "left",
        "axes.titlesize": 11,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "savefig.dpi": 200,
        "figure.constrained_layout.use": True,
    }
)


def save(fig, path):
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def thermal_response(path, config, twin, programmes, readings, predicted, truth):
    fig, axes = plt.subplots(5, 2, figsize=(12, 14.5), sharex="col", sharey="row")
    titles = dict(setup="Setup programme (used for fitting)", held_out="Held-out programme (never used for fitting)")
    for col, name in enumerate(programmes):
        guess, real = predicted[name], truth[name]
        minutes, axis = guess["t"] / 60, axes[:, col]
        axis[0].plot(minutes, guess["setpoint"], color=INK, lw=1.2, ls="--", label="setpoint")
        for body, colour, T in zip(twin.network.bodies, COLOURS, guess["temperatures"].T):
            axis[0].plot(minutes, T, color=colour, label=body.replace("_", " "))
        axis[0].set_title(f"{titles[name]}\nTwin: temperature of each body")
        sensor_t, values = readings[name]
        for label, colour, v in zip(config["sensors"]["names"], COLOURS, values.T):
            axis[1].plot(sensor_t / 60, v, ".", ms=2.5, color=colour, label=label)
        axis[1].set_title("Virtual sensor readings (noise, lag and rounding included)")
        for row, parts in ((2, ((0, "x"), (1, "y"))), (3, ((2, "z"),))):
            for i, letter in parts:
                axis[row].plot(
                    minutes,
                    real["displacement_nm"][:, i],
                    color=COLOURS[i],
                    lw=5,
                    alpha=0.3,
                    label=f"{letter}, stand-in instrument",
                )
                axis[row].plot(
                    minutes, guess["displacement_nm"][:, i], color=COLOURS[i], lw=1.5, label=f"{letter}, twin"
                )
        axis[2].set_title("Sideways displacement of the sample relative to the tip")
        axis[3].set_title("Height displacement (positive: surface towards tip)")
        axis[4].plot(
            minutes, real["cantilever_bending_nm"], color=COLOURS[4], lw=5, alpha=0.3, label="stand-in instrument"
        )
        axis[4].plot(minutes, guess["cantilever_bending_nm"], color=COLOURS[4], lw=1.5, label="twin")
        axis[4].set_title("Cantilever bending (assumed 5 nm/K of tip-mount warming)")
        axis[4].set_xlabel("Minutes since heating started")
    for ax, unit in zip(axes[:, 0], ("Rise above ambient (K)", "Rise above ambient (K)", "nm", "nm", "nm")):
        ax.set_ylabel(unit)
    for ax in axes[:, 1]:
        ax.legend(loc="upper right", markerscale=4)
    save(fig, path)


def scans(path, config, reference, rows):
    size = config["scan"]["size_nm"] / 1000
    fig, axes = plt.subplots(len(rows), 5, figsize=(17, 2.9 * len(rows)))
    true_scale = {"vmin": 0, "vmax": reference.max()}
    for line, (name, row) in zip(axes, rows.items()):
        x, y, z = row["numbers"]["drift_over_scan_nm"]
        pictures = (
            ("Reference, no drift", reference, true_scale),
            (f"Recorded, z {z:+.0f} nm", row["raw"], {}),
            ("Recorded, lines levelled", level_lines(row["raw"]), {}),
            ("Steered by the twin", row["steered"], true_scale),
            ("Steered, lines levelled", level_lines(row["steered"]), {}),
        )
        for ax, (title, picture, scale) in zip(line, pictures):
            shown = ax.imshow(picture, origin="lower", extent=(0, size, 0, size), cmap="gray", **scale)
            ax.set_title(title, fontsize=10)
            ax.grid(False)
            fig.colorbar(shown, ax=ax, shrink=0.8).set_label("nm", color=SOFT)
        line[0].set_ylabel(f"{name.capitalize()}\n(min {row['minute']:g}; x {x:+.0f}, y {y:+.0f} nm)\nslow axis (µm)")
    for ax in axes[-1]:
        ax.set_xlabel("fast axis (µm)")
    save(fig, path)


def height_profile(path, config, reference, rows):
    n, size = config["scan"]["pixels"], config["scan"]["size_nm"]
    column = int(600 / size * n)
    slow = (np.arange(n) + 0.5) * size / n / 1000
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, name in zip(axes, ("during heating", "end of hold")):
        base = reference[:, column]
        for label, picture, colour, style in (
            ("true surface", reference, INK, "--"),
            ("as recorded", rows[name]["raw"], ORANGE, "-"),
            ("steered by the twin", rows[name]["steered"], BLUE, "-"),
        ):
            ax.plot(slow, picture[:, column] - picture[0, column] + base[0], style, color=colour, label=label, lw=1.6)
        ax.set(title=f"Profile over a 60 nm hill: {name}", xlabel="slow axis (µm)", ylabel="apparent height (nm)")
        ax.legend()
    save(fig, path)


def waiting_time(path, config, sweep):
    limit = config["sweep"]["drift_limit_nm_per_scan"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
    for ax, key, title in zip(axes, ("sideways_nm", "height_nm"), ("Sideways drift", "Height drift")):
        for colour, (rate, curve) in zip(COLOURS, sweep.items()):
            ax.plot(curve["wait_min"], curve[key], color=colour, label=f"{rate:g} K/min")
        ax.set(
            title=f"{title} during one 256 s scan",
            xlabel="minutes waited after the plateau is reached",
            ylabel="nm",
            yscale="log",
        )
        ax.legend(title="heating rate")
    axes[0].axhline(limit, color=INK, lw=1, ls="--")
    axes[0].text(1, limit * 0.93, "one pixel", va="top", fontsize=9)
    save(fig, path)


def repeatability(path, cycles):
    """cycles: {"stand-in instrument": [cycle, time, xyz], "twin": [cycle, time, xyz]}, each relative to its start."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    real, twin = cycles["stand-in instrument"], cycles["twin"]
    for i, (ax, letter) in enumerate(zip(axes, "xyz")):
        for number, colour in enumerate(COLOURS[: len(real)]):
            minutes = np.arange(len(real[number])) / 60
            ax.plot(minutes, real[number][:, i], color=colour, lw=5, alpha=0.3, label=f"cycle {number + 1}, instrument")
            ax.plot(minutes, twin[number][:, i], color=colour, lw=1.3, label=f"cycle {number + 1}, twin")
        ax.set(title=f"{letter} drift since the start of the cycle", xlabel="minutes", ylabel="nm")
    axes[0].legend(fontsize=8)
    fig.suptitle("Three identical heating cycles back to back: the twin against the stand-in instrument", y=1.08)
    save(fig, path)


def sensitivity(path, effects):
    order = sorted(effects, key=lambda k: effects[k][2])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, pick, title in (
        (axes[0], lambda e: float(np.hypot(*e[:2])), "Sideways drift"),
        (axes[1], lambda e: e[2], "Height drift"),
    ):
        values = [pick(effects[k]) for k in order]
        ax.barh(order, values, color=BLUE, height=0.6)
        for row, v in enumerate(values):
            ax.text(v, row, f" {v:.0f}", va="center", fontsize=9)
        ax.grid(axis="y", visible=False)
        ax.set(title=f"{title}: rms change when the value rises 25 %", xlabel="nm")
    save(fig, path)


def model_comparison(path, out):
    """One row per model; the twenty wrong wirings are drawn as one row of dots."""
    wrong = [n for n in out["related"] if n.startswith("Wrong wiring")]
    names = sorted((n for n in out["related"] if n not in wrong), key=lambda n: out["related"][n]["height_ratio"])
    rows = [*names, "Wrong wiring (20 random diagrams)"][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 11), sharey=True)
    for ax, key, title in zip(axes, ("height_ratio", "sideways_ratio"), ("Height", "Sideways")):
        for group, colour, label in (
            ("related", BLUE, "instruments like the twin"),
            ("foreign", ORANGE, "instruments built differently"),
        ):
            ax.plot(
                [out[group][n][key] for n in names],
                [rows.index(n) for n in names],
                "o",
                ms=7,
                color=colour,
                label=label,
            )
            ax.plot([out[group][n][key] for n in wrong], [0] * len(wrong), "o", ms=5, alpha=0.4, color=colour)
        ax.axvline(1, color=INK, lw=1, ls="--")
        ax.set(
            xscale="log",
            yticks=range(len(rows)),
            yticklabels=rows,
            xlabel="error relative to the full twin (right is worse)",
        )
        ax.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5×", "1×", "2×", "5×", "10×", "20×"])
        ax.minorticks_off()
        ax.set_title(f"{title} error during one scan, unseen programmes")
    axes[0].legend(loc="upper right")
    save(fig, path)


def restarts(path, fits):
    """Thirty fits of the same data: what they agree on and what they do not."""
    bodies = list(fits[0]["peak_K"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), width_ratios=[2, 1])
    spread = np.random.default_rng(0).uniform(-0.15, 0.15, len(fits))
    for i, (body, colour) in enumerate(zip(bodies, COLOURS)):
        axes[0].plot(i + spread, [f["peak_K"][body] for f in fits], "o", ms=5, alpha=0.6, color=colour)
    axes[0].set_xticks(range(len(bodies)), [b.replace("_", " ") for b in bodies])
    axes[0].set(title="Peak temperature of each body, 30 fits to the same data", ylabel="K above room")
    for i in range(3):
        values = np.array([f["peak_drift_nm"][i] for f in fits])
        axes[1].plot(i + spread, 100 * (values / np.median(values) - 1), "o", ms=5, alpha=0.6, color=COLOURS[i])
    axes[1].set_xticks(range(3), ["x", "y", "z"])
    axes[1].set(title="Peak drift they predict", ylabel="% from the median fit")
    save(fig, path)


def heating_plans(path, plans):
    """The same surface scanned after three heating plans. Each image uses its own full grey range."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    for ax, (name, detail, r) in zip(axes, plans):
        ax.imshow(r["image"], cmap="gray", origin="lower", extent=(0, 2, 0, 2))
        ax.set(
            xlabel="µm", title=f"{name}\n{detail}\nheight {r['height_nm']:.0f} nm, sideways {r['sideways_nm']:.0f} nm"
        )
        ax.grid(False)
    save(fig, path)


def repaired_images(path, config, reference, scans):
    """Images taken without steering, then repaired with the predicted drift on a larger canvas."""
    size = config["scan"]["size_nm"] / 1000
    level = lambda h: h - np.nanmedian(h, axis=1, keepdims=True)
    fig, axes = plt.subplots(2, len(scans), figsize=(3.6 * len(scans), 7.6), sharex=True, sharey=True)
    low, high = np.percentile(level(reference), [1, 99.5])
    for column, (name, row) in zip(axes.T, scans.items()):
        with np.errstate(all="ignore"):
            pictures = (level(row["raw"]), level(row["repaired"]))
        for ax, picture, label in zip(column, pictures, ("recorded", "repaired afterwards")):
            edge = (picture.shape[0] * size / config["scan"]["pixels"] - size) / 2
            ax.imshow(picture, cmap="gray", vmin=low, vmax=high, origin="lower", extent=(-edge, size + edge) * 2)
            ax.plot([0, size, size, 0, 0], [0, 0, size, size, 0], "--", color=ORANGE, lw=1.5)
            ax.set(title=f"{label}, {name}", xlim=(-0.4, size + 0.4), ylim=(-0.4, size + 0.4))
            ax.grid(False)
    save(fig, path)


def fair_test(path, rows):
    """One dot per hidden microscope: the height error in one scan, for each method."""
    kinds, methods = list(dict.fromkeys(r["kind"] for r in rows)), list(rows[0]["sideways_height_nm"])
    fig, axes = plt.subplots(1, len(kinds), figsize=(4.6 * len(kinds), 4.4), sharey=True)
    spread = np.random.default_rng(0)
    for ax, kind in zip(axes, kinds):
        for x, method in enumerate(methods):
            values = np.array([r["sideways_height_nm"][method][1] for r in rows if r["kind"] == kind])
            colour = BLUE if method == "model fitted to images" else "#9a9a9a"
            ax.plot(x + spread.uniform(-0.15, 0.15, len(values)), values, "o", ms=5, alpha=0.5, color=colour)
            ax.plot([x - 0.3, x + 0.3], [np.median(values)] * 2, color=INK, lw=2.5)
        ax.set(yscale="log", title=kind)
        ax.set_xticks(range(len(methods)), [m.replace(" ", "\n") for m in methods])
    axes[0].set(ylabel="height error in one scan, nm (line: median)")
    save(fig, path)


def drift_speed(path, images, result):
    """One picture for each kind of drift speed, and the simulated speed during a real heating programme."""
    fig, axes = plt.subplots(1, 6, figsize=(19, 3.9), width_ratios=[1] * 5 + [1.5])
    for ax, (name, picture) in zip(axes, images.items()):
        ax.imshow(picture, cmap="gray", origin="lower", extent=(0, 2, 0, 2))
        ax.set(title=name, xticks=[], yticks=[])
        ax.grid(False)
    minutes, speed = result["t"] / 60, np.gradient(result["displacement_nm"], result["t"], axis=0) * 60
    for i, name in enumerate("xy"):
        axes[-1].plot(minutes, speed[:, i], color=COLOURS[i], label=name)
    axes[-1].set(title="drift speed, nm per min", xlabel="minutes", xlim=(0, 60))
    axes[-1].legend()
    save(fig, path)


def machine_from_images(path, p):
    """Top: calibrate one machine from images. Bottom: use it on a new heating programme."""
    level = lambda h: h - np.nanmedian(h, axis=1, keepdims=True)
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.6))

    def show(ax, picture, title, edge=0.0, size=2.0):
        low, high = np.nanpercentile(picture, [0.5, 99.5])
        ax.imshow(picture, cmap="afmhot", vmin=low, vmax=high, origin="lower", extent=(-edge, size + edge) * 2)
        ax.set(title=title, xticks=[], yticks=[])
        ax.grid(False)

    show(axes[0, 0], p["reference"], "1. Reference image, in equilibrium", 0.8)
    axes[0, 0].plot([0, 2, 2, 0, 0], [0, 0, 2, 2, 0], color=BLUE, lw=2)
    show(axes[0, 1], level(p["heated"][1]), "2. One of the scans while heating")
    seen_t, seen = p["seen"]
    for i, name in enumerate("xyz"):
        scale = 10 if i == 2 else 1
        axes[0, 2].plot(p["true"][0] / 60, p["true"][1][:, i] / scale, color=COLOURS[i], alpha=0.35, lw=5)
        axes[0, 2].plot(seen_t / 60, seen[:, i] / scale, ".", ms=3, color=COLOURS[i], label=name if i < 2 else "z ÷ 10")
    axes[0, 2].set(title="3. Drift read from the images, nm\n(band: truth)", xlabel="minutes")
    axes[0, 2].legend()
    t, truth, forecast = p["new"]
    rise, rate, hold = p["plan"][:3]
    for i in range(3):
        scale = 10 if i == 2 else 1
        axes[0, 3].plot(t / 60, truth[:, i] / scale, color=COLOURS[i], alpha=0.35, lw=5)
        axes[0, 3].plot(t / 60, forecast[:, i] / scale, color=COLOURS[i], lw=1.5)
    title = f"4. Forecast for a new programme, nm\n+{rise:.0f} K at {rate:.0f} K/min, hold {hold:.0f} min"
    axes[0, 3].set(title=title, xlabel="minutes")
    show(axes[1, 0], level(p["pair"][0]), "5. New image, lines along x")
    show(axes[1, 1], remove_slope(p["pair"][1]).T, "6. New image, lines along y")
    show(axes[1, 2], p["corrected"], "7. Both corrected and merged", 0.5)
    axes[1, 2].plot([0, 2, 2, 0, 0], [0, 0, 2, 2, 0], "--", color=BLUE, lw=2)
    inner = (p["reference"].shape[0] - 429) // 2
    show(axes[1, 3], p["reference"][inner:-inner, inner:-inner], "8. Reference, same area", 0.5)
    save(fig, path)
