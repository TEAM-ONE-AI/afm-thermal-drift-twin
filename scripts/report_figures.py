"""The two figures of the 2-page report (docs/Thermal_Drift_Twin_Report.pdf), in the Team One style.

    uv run python -m scripts.report_figures

FIG. 1  calibration from images: the reference, a scan taken while heating, and the drift read from the strips with
        the twin fitted to it (seed 3, microscope 0, as in the notebook).
FIG. 2  the blind test (seed 20261220): one hidden microscope under its new heating programme, the drift every method
        missed per microscope, and three heating plans.
"""

import json

import matplotlib
import matplotlib.patches

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from scripts import fair_test as exam  # noqa: E402
from thermal_drift_twin import scan as sc  # noqa: E402
from thermal_drift_twin.paths import RESULTS, ROOT  # noqa: E402
from thermal_drift_twin.twin import DriftTwin, heating  # noqa: E402

OUT = ROOT / "docs" / "figures"
CONFIG_LINKS = list(__import__("thermal_drift_twin.paths", fromlist=["CONFIG"]).CONFIG["twin"]["conductance_W_per_K"])
EXAM = RESULTS / "fair_test" / "seed_20261220"  # the headline test: fresh seed, run once

# Team One tokens (Paper theme)
PAPER, INK, MUTED, RULE = "#F4F2EC", "#0E110F", "#565C58", "#D3D0C7"
GREEN, TINT, OCHRE, SLATE = "#1F5A3D", "#DDE7DF", "#9A5B12", "#35557A"
for font in (ROOT / "docs" / "brand" / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(font))
plt.rcParams.update(
    {
        "font.family": "Geist",
        "font.size": 7.5,
        "axes.facecolor": PAPER,
        "figure.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "axes.edgecolor": RULE,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.titlesize": 8.5,
        "axes.titleweight": "medium",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": RULE,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "text.color": INK,
    }
)


def panel(ax, letter, title):
    ax.set_title(f"{letter}  {title}", color=INK)


def picture(ax, image, letter, title, low, high):
    ax.imshow(image, origin="lower", cmap="afmhot", vmin=low, vmax=high, extent=(0, 2, 0, 2))
    ax.set(xticks=[0, 1, 2], yticks=[0, 1, 2], xlabel="µm")
    ax.grid(False)
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_color(RULE)
    panel(ax, letter, title)


def calibration_figure():
    calibration, microscope, _ = exam.simulate_calibration(seed=3, number=0)
    twin = DriftTwin.textbook()
    seen_t, seen = twin.drift_from_images(calibration)
    fitted = twin.calibrate(calibration)
    t, setpoint = heating(calibration.programme)
    truth = microscope.run_setpoint(t, setpoint)["displacement_nm"]
    forecast = fitted.drift(calibration.programme)[1]
    heater_off = 60 * (calibration.programme[0] / calibration.programme[1] + calibration.programme[2])

    table = fitted.predict(calibration.programme)
    minutes = table["time_s"] / 60
    sensor_minutes = np.arange(len(calibration.sensors)) * fitted.config["sensors"]["sample_every_s"] / 60

    fig = plt.figure(figsize=(7.3, 3.2), layout="none")
    top = fig.add_gridspec(
        1, 4, width_ratios=[1.2, 1.2, 0.85, 0.85], wspace=0.42, left=0.05, right=0.99, top=0.95, bottom=0.69
    )
    bottom = fig.add_gridspec(1, 3, wspace=0.3, left=0.05, right=0.99, top=0.43, bottom=0.14)

    ax = fig.add_subplot(top[0])
    ax.axvspan(0, heater_off / 60, color=TINT, lw=0)
    parts = ["stage", "sample", "holder", "scanner", "tip_mount", "frame"]
    shades = [GREEN, OCHRE, SLATE, INK, MUTED, "#8F9590"]
    for part, shade in zip(parts, shades):
        ax.plot(minutes, table[f"{part}_K"], color=shade, lw=1, label=part.replace("_", " "))
    ax.set(xlabel="minutes", xlim=(0, minutes.iloc[-1]))
    ax.legend(fontsize=5.6, handlelength=1, labelspacing=0.2, loc="upper right")
    panel(ax, "a", "Six parts, K above room")

    ax = fig.add_subplot(top[1])
    ax.axvspan(0, heater_off / 60, color=TINT, lw=0)
    names = fitted.config["sensors"]["names"]
    for i, (name, shade) in enumerate(zip(names, [GREEN, OCHRE, SLATE, INK])):
        ax.plot(sensor_minutes, calibration.sensors[:, i], ".", color=shade, ms=1.2)
        ax.plot(minutes, table[f"{name}_K"], color=shade, lw=0.8, label=name.split(" ", 1)[1])
    ax.set(xlabel="minutes", xlim=(0, minutes.iloc[-1]))
    ax.legend(fontsize=5.6, handlelength=1, labelspacing=0.2, loc="upper right")
    panel(ax, "b", "Four thermometers, K")

    k = 8
    reference = sc.level_lines(calibration.reference[114:400, 114:400])
    low, high = np.percentile(reference, [1, 99.5])
    picture(fig.add_subplot(top[2]), reference, "c", "Reference", low, high)
    picture(
        fig.add_subplot(top[3]),
        sc.level_lines(calibration.scans[k]),
        "d",
        f"Scan at {calibration.scan_start_s[k] / 60:.0f} min",
        low,
        high,
    )
    for i, axis in enumerate("xyz"):
        ax = fig.add_subplot(bottom[i])
        ax.axvspan(0, heater_off / 60, color=TINT, lw=0)
        ax.plot(t / 60, truth[:, i], color=RULE, lw=4, solid_capstyle="butt", label="truth (hidden)")
        ax.plot(seen_t / 60, seen[:, i], ".", color=INK, ms=1.6, label="read from strips")
        ax.plot(t / 60, forecast[:, i], color=GREEN, lw=1.2, label="fitted twin")
        ax.set(xlabel="minutes", xlim=(0, t[-1] / 60))
        panel(ax, "efg"[i], f"{axis} drift, nm")
        if i == 2:
            handles, labels = ax.get_legend_handles_labels()
            band = matplotlib.patches.Patch(color=TINT, label="heater on")
            fig.legend(
                [*handles, band],
                [*labels, "heater on"],
                loc="upper center",
                bbox_to_anchor=(0.52, 0.0),
                ncol=4,
                fontsize=6.5,
                handlelength=1.4,
            )
    fig.savefig(OUT / "report_fig1_calibration.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def results_figure():
    marks = json.loads((EXAM / "marks.json").read_text())
    rows = marks["rows"]
    predictions = np.load(EXAM / "predictions.npz")
    ours = "model fitted to images"
    z = np.array([r["sideways_height_nm"][ours][1] for r in rows])
    n = int(np.argsort(z)[len(z) // 2])  # the microscope in the middle
    microscope, plan, _ = exam.draw(marks["seed"], n, None)
    t, setpoint = exam.setpoint_of([plan])
    truth = microscope.run_setpoint(t, setpoint)["displacement_nm"]
    forecast = predictions[f"{n}|{ours}"]
    forecast_t = np.arange(len(forecast)) * exam.KEEP_EVERY_S
    heater_off = 60 * (plan[0] / plan[1] + plan[2])

    fig = plt.figure(figsize=(7.3, 1.9), layout="none")
    grid = fig.add_gridspec(1, 4, width_ratios=[1.1, 1.3, 1.3, 0.9], wspace=0.75, left=0.06, right=0.99)
    ax = fig.add_subplot(grid[0])
    ax.axvspan(0, heater_off / 60, color=TINT, lw=0)
    ax.plot(t / 60, truth[:, 2] / 1000, color=OCHRE, lw=3.2, label="truth")
    ax.plot(forecast_t / 60, forecast[:, 2] / 1000, color=GREEN, lw=1.1, label="forecast")
    ax.set(xlabel="minutes", ylabel="z drift, µm", xlim=(0, t[-1] / 60))
    ax.legend(loc="center right", bbox_to_anchor=(1.02, 0.6), fontsize=6.3, handlelength=1.2)
    panel(ax, "a", "A hidden microscope")

    methods = [
        ("no correction", "none", MUTED),
        ("constant speed", "constant speed", OCHRE),
        ("live sensors", "live sensors", SLATE),
        ("no physics, fitted to images", "no physics", MUTED),
        ("model fitted to sensors", "twin, sensors", SLATE),
        (ours, "twin, images", GREEN),
    ]
    rng = np.random.default_rng(0)
    for col, (which, title) in enumerate(((1, "z missed in one scan, nm"), (0, "Sideways missed, nm"))):
        ax = fig.add_subplot(grid[1 + col])
        for y, (key, _label, colour) in enumerate(methods):
            values = np.array([r["sideways_height_nm"][key][which] for r in rows])
            ax.scatter(values, y + rng.uniform(-0.22, 0.22, len(values)), s=4, color=colour, lw=0)
            ax.plot([np.median(values)] * 2, [y - 0.35, y + 0.35], color=INK, lw=1)
        ax.set(xscale="log", ylim=(-0.6, len(methods) - 0.4))
        ax.set_yticks(range(len(methods)), [m[1] for m in methods] if col == 0 else [])
        ax.grid(axis="y", visible=False)
        panel(ax, "bc"[col], title)

    plans = json.loads((RESULTS / "numbers.json").read_text())["drift_over_one_scan_by_heating_plan_nm"]
    ax = fig.add_subplot(grid[3])
    values = [p["height"] for p in plans.values()]
    bars = ax.bar(range(3), values, color=[OCHRE, OCHRE, GREEN], width=0.62)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 15,
            f"{value:.0f}",
            ha="center",
            fontsize=6.8,
            family="Geist Mono",
        )
    ax.set_xticks(range(3), ["fast", "slow", "hold"])
    ax.set(ylabel="z drift in one scan, nm")
    ax.grid(axis="x", visible=False)
    panel(ax, "d", "Heating plans")
    fig.savefig(OUT / "report_fig2_results.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return n, plan


def network_figure():
    """The heat model as a simple diagram, laid out roughly as the parts sit: which parts are joined, no numbers.

    The tip mount hangs from the frame above the sample; the sample sits on the stage, the stage on the holder, the
    holder on the scanner, and the scanner on the frame.
    """
    where = {
        "tip_mount": (1.6, 4.0),
        "sample": (1.6, 3.0),
        "stage": (1.6, 2.2),
        "holder": (1.6, 1.4),
        "scanner": (1.6, 0.6),
        "frame": (3.4, 2.3),
    }
    rooms = {"stage": (0.35, 1.55), "holder": (0.35, 0.95), "frame": (4.55, 2.3)}
    fig, ax = plt.subplots(figsize=(3.4, 2.0), layout="none")
    fig.subplots_adjust(0, 0, 1, 1)
    for link in CONFIG_LINKS:
        a, b = link.split("-")
        end = rooms[a] if b == "ambient" else where[b]
        if {a, b} in ({"scanner", "frame"}, {"tip_mount", "frame"}):  # the frame holds the scanner and the tip
            corner = (where["frame"][0], where[a if a != "frame" else b][1])
            ax.plot(*zip(where[a if a != "frame" else b], corner, where["frame"]), color=MUTED, lw=1.2, zorder=1)
            continue
        ax.plot(*zip(where[a], end), color=MUTED, lw=1.2, zorder=1)
    for part, (x, y) in where.items():
        ax.text(
            x,
            y,
            part.replace("_", " "),
            ha="center",
            va="center",
            fontsize=7,
            color=INK,
            zorder=2,
            bbox=dict(boxstyle="square,pad=0.35", fc=PAPER, ec=GREEN if part == "stage" else INK, lw=0.8),
        )
    for x, y in rooms.values():
        ax.text(
            x,
            y,
            "room",
            ha="center",
            va="center",
            fontsize=6.5,
            color=MUTED,
            zorder=2,
            bbox=dict(boxstyle="square,pad=0.25", fc=RULE, ec="none"),
        )
    ax.annotate(
        "heater",
        xy=(1.3, 2.2),
        xytext=(0.05, 2.2),
        fontsize=7,
        color=OCHRE,
        va="center",
        arrowprops=dict(arrowstyle="-|>", color=OCHRE, lw=1.2),
    )
    ax.set(xlim=(-0.1, 4.95), ylim=(0.2, 4.4))
    ax.axis("off")
    fig.savefig(OUT / "report_model_network.png", dpi=300, facecolor=PAPER)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    network_figure()
    calibration_figure()
    print("FIG. 2 microscope and plan:", results_figure())


if __name__ == "__main__":
    main()
