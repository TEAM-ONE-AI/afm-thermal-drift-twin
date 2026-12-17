"""Draw the model and trace one example from heating programme to image, with the textbook values of config.toml.

uv run python -m scripts.explain_model
"""

import copy

import matplotlib.pyplot as plt
import numpy as np

from thermal_drift_twin import scan as sc
from thermal_drift_twin.figures import COLOURS, SOFT, save
from thermal_drift_twin.instrument import textbook_twin
from thermal_drift_twin.paths import CONFIG, RESULTS
from thermal_drift_twin.thermal import HeatingProgramme

CHANGED_LINK, FACTOR = "stage-holder", 3.0
PLACES = {  # where each body is drawn
    "tip_mount": (5.0, 5.2),
    "sample": (2.2, 5.2),
    "stage": (2.2, 3.6),
    "holder": (2.2, 2.0),
    "scanner": (5.0, 2.0),
    "frame": (7.8, 3.6),
}
ROOM_AIR = {"stage": (3.9, 3.6), "holder": (2.2, 0.6), "frame": (7.8, 1.6)}  # the same air, drawn three times


def draw_network(ax, config):
    twin = config["twin"]
    for link, g in twin["conductance_W_per_K"].items():
        (x0, y0), (x1, y1) = (PLACES.get(b) or ROOM_AIR[link.split("-")[0]] for b in link.split("-"))
        ax.plot([x0, x1], [y0, y1], color=SOFT, lw=1 + 5 * g**0.5, alpha=0.45, zorder=1)
        share = 0.72 if link == "stage-ambient" else 0.5
        ax.text(
            x0 + share * (x1 - x0),
            y0 + share * (y1 - y0),
            f"{g:g}",
            ha="center",
            va="center",
            fontsize=10,
            bbox={"fc": "white", "ec": "none", "pad": 1.5},
            zorder=2,
        )
    for (body, heat), colour in zip(twin["heat_capacity_J_per_K"].items(), COLOURS):
        dx, dy, dz = twin["drift_nm_per_K"][body]
        text = f"{body.replace('_', ' ').upper()}\nstores {heat:g} J/K\nx {dx:+g}  y {dy:+g}  z {dz:+g} nm/K"
        box = {"boxstyle": "round,pad=0.5", "fc": "white", "ec": colour, "lw": 2.5}
        ax.text(*PLACES[body], text, ha="center", va="center", fontsize=9.5, bbox=box, zorder=3)
    for x, y in ROOM_AIR.values():
        box = {"boxstyle": "round,pad=0.4", "fc": "#e7e7e7", "ec": "none"}
        ax.text(x, y, "room air, 25 °C", ha="center", va="center", fontsize=9, bbox=box, zorder=3)
    ax.annotate("", (1.15, 3.6), (0.0, 3.6), arrowprops={"arrowstyle": "-|>", "lw": 3, "color": COLOURS[1]}, zorder=2)
    ax.text(0.0, 3.8, "INPUT\nheater\n(0 to 15 W)", fontsize=9.5, va="bottom")
    ax.set(xlim=(-0.3, 9.3), ylim=(0, 6))
    ax.set_title("The model: six bodies that store heat (boxes), nine links that conduct it (lines, W/K)")
    ax.axis("off")


def trace(config, moment):
    """Textbook twin, held-out programme, one scan."""
    twin = textbook_twin(config)
    result = twin.run(HeatingProgramme(**config["programmes"]["held_out"]))
    x, y, pixel_time = sc.raster(config["scan"])
    start = 60 * config["scan"]["start_min"][moment]
    moved = sc.displacement_during_scan(result["t"], result["displacement_nm"], start, pixel_time)
    warming = result["temperatures"][round(start + pixel_time[-1, -1])] - result["temperatures"][round(start)]
    return twin, result, sc.image(x, y, moved), moved[-1, -1], warming


def draw_example(axes, config, moment, label):
    twin, result, picture, moved, warming = trace(config, moment)
    minutes, size = result["t"] / 60, config["scan"]["size_nm"] / 1000
    start = config["scan"]["start_min"][moment]
    for body, colour, T in zip(twin.network.bodies, COLOURS, result["temperatures"].T):
        axes[0].plot(minutes, T, color=colour, label=body.replace("_", " "))
    for i, letter in enumerate("xyz"):
        axes[1].plot(
            minutes,
            result["displacement_nm"][:, i] / (10 if letter == "z" else 1),
            color=COLOURS[i],
            label=letter if letter != "z" else "z ÷ 10",
        )
    for ax in axes[:2]:
        ax.axvspan(start, start + 256 / 60, color=SOFT, alpha=0.2, lw=0)
        ax.set(xlim=(0, 60), xlabel="minutes (grey: the scan)")
    axes[0].set(title=f"{label}\n1. temperatures", ylabel="K above room")
    axes[1].set(title="2. drift = sum of (K × nm/K)", ylabel="nm")
    for ax, shown, title in (
        (axes[2], picture, f"3. recorded image\nz climbs {moved[2]:+.0f} nm in the scan"),
        (
            axes[3],
            sc.level_lines(picture),
            f"4. after levelling\nx {moved[0]:+.0f}, y {moved[1]:+.0f} nm, bottom to top",
        ),
    ):
        ax.imshow(shown, origin="lower", extent=(0, size, 0, size), cmap="gray")
        ax.set(title=title, xlabel="µm")
        ax.grid(False)
    print(label, "| drift in scan", moved.round(1))
    for body, dT, k in zip(twin.network.bodies, warming, twin.drift):
        print(f"   {body:10s} warms {dT:+.3f} K -> x {dT * k[0]:+.1f}  y {dT * k[1]:+.1f}  z {dT * k[2]:+.1f} nm")


def main():
    config = CONFIG
    changed = copy.deepcopy(config)
    changed["twin"]["conductance_W_per_K"][CHANGED_LINK] *= FACTOR
    examples = (
        (config, "end of hold", "A. Scan at end of hold"),
        (changed, "end of hold", f"B. As A, stage to holder link × {FACTOR:g}"),
        (config, "during heating", "C. As A, but scan during heating"),
    )
    fig = plt.figure(figsize=(14, 18))
    grid = fig.add_gridspec(4, 4, height_ratios=[1.8, 1, 1, 1])
    draw_network(fig.add_subplot(grid[0, :]), config)
    for row, (setup, moment, label) in enumerate(examples, 1):
        axes = [fig.add_subplot(grid[row, i]) for i in range(4)]
        draw_example(axes, setup, moment, label)
        axes[0].legend(loc="upper right", fontsize=7.5)
        axes[1].legend(loc="upper right", fontsize=8)
    save(fig, RESULTS / "0_model.png")

    alone = plt.figure(figsize=(14, 6))  # the network on its own, for docs/METHOD.md
    draw_network(alone.add_subplot(), config)
    save(alone, RESULTS / "0_model_network.png")


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    main()
