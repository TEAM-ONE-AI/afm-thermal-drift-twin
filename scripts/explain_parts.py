"""Draw the parts of the microscope in the twin, and the direction in which each one moves the image.

uv run python -m scripts.explain_parts     # writes reports/14_parts.png
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

from thermal_drift_twin.figures import COLOURS, INK, ORANGE, save
from thermal_drift_twin.paths import CONFIG
from thermal_drift_twin.paths import RESULTS as OUT

UP, DOWN = "sample up, towards the tip", "tip up, away from the sample"
PARTS = {  # body: (what it is in the challenge's drawing, what warming does)
    "tip_mount": ("cantilever holder and optical lever", "grows down: tip towards the sample"),
    "frame": ("supporting structure", DOWN),
    "sample": ("sample on its puck", UP),
    "stage": ("stage heater", UP),
    "holder": ("sample holder, with the 4 sensors", UP),
    "scanner": ("XYZ piezo scanner", UP),
}

BLOCKS = {  # x, y, width, height of every piece of each part
    "frame": [(0, 0, 10, 0.7), (0, 0.7, 1, 8.3), (0, 8.2, 6.2, 0.8)],
    "tip_mount": [(4.6, 6.7, 1.4, 1.5)],
    "sample": [(4.6, 5.1, 2.8, 0.35)],
    "stage": [(4.1, 4.5, 3.8, 0.6)],
    "holder": [(3.8, 3.0, 4.4, 1.5)],
    "scanner": [(4.6, 0.7, 2.8, 2.3)],
}


def drawing(ax):
    colour = dict(zip(CONFIG["twin"]["heat_capacity_J_per_K"], COLOURS))
    for body, shapes in BLOCKS.items():
        for x, y, w, h in shapes:
            ax.add_patch(Rectangle((x, y), w, h, facecolor=colour[body], edgecolor=INK, alpha=0.45))
    ax.add_patch(Polygon([(5.9, 6.75), (7.2, 6.3), (7.2, 6.2), (5.9, 6.6)], color=INK))
    ax.add_patch(Polygon([(7.0, 6.25), (7.25, 6.25), (7.12, 5.75)], color=INK))
    names = {"frame": (2.2, 8.6), "tip_mount": (5.3, 7.4), "stage": (5.6, 4.8), "holder": (5.6, 3.75)}
    for body, (x, y) in (names | {"scanner": (6.0, 1.5)}).items():
        ax.text(x, y, body.replace("_", " "), ha="center", va="center", fontsize=12)
    ax.text(7.6, 5.27, "sample", va="center", fontsize=12)
    ax.text(7.45, 6.0, "tip", va="center", fontsize=12)
    push = dict(color=ORANGE, width=0.09, head_width=0.35, length_includes_head=True, zorder=5)
    ax.arrow(8.9, 1.5, 0, 3.4, **push)
    ax.text(9.1, 3.1, "warm parts\nbelow lift\nthe sample", fontsize=10, va="center")
    ax.arrow(6.3, 8.0, 0, -1.1, **push)
    ax.arrow(-0.6, 4.2, 0, 3.4, **push)
    ax.text(-0.9, 5.9, "a warm frame\nlifts the tip", fontsize=10, va="center", ha="right")
    ax.set(xlim=(-3.6, 12), ylim=(-0.2, 9.4), aspect="equal")
    ax.axis("off")


def table(ax):
    rows = []
    for body, (meaning, effect) in PARTS.items():
        part, (x, y, z) = CONFIG["twin"]["expansion"][body], CONFIG["twin"]["drift_nm_per_K"][body]
        origin = f"{part['material']}: {part['per_MK']:.0f} × {abs(part['length_mm'][2]):g} mm"
        image = "image too high" if z > 0 else "image too low"
        rows.append([body.replace("_", " "), meaning, effect, origin, f"{z:+.0f}", image, f"{x:+.0f}, {y:+.1f}"])
    head = [
        "part",
        "in the challenge",
        "when it warms",
        "expansion (1e-6/K) × length",
        "z, nm/K",
        "seen as",
        "x, y, nm/K",
    ]
    grid = ax.table(
        rows, colLabels=head, loc="center", cellLoc="left", colWidths=[0.08, 0.24, 0.23, 0.19, 0.07, 0.11, 0.08]
    )
    grid.auto_set_font_size(False)
    grid.set_fontsize(10.5)
    grid.scale(1, 2)
    for (row, _), cell in grid.get_celld().items():
        cell.set(edgecolor="#dddddd")
        if row == 0:
            cell.get_text().set_weight("bold")
    ax.axis("off")


def main():
    fig, axes = plt.subplots(2, 1, figsize=(15, 11), height_ratios=[1.5, 1])
    drawing(axes[0])
    table(axes[1])
    axes[1].set_title(
        "x, y: zero if a part were perfectly centred under the tip. The sign depends on the machine, so it is fitted.",
        fontsize=12,
    )
    save(fig, OUT / "14_parts.png")


if __name__ == "__main__":
    main()
