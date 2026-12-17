"""The explainer video, animated with Manim: spoken text, graphics and timing in one place.

    pixi run --manifest-path scripts/video/pixi.toml video

writes reports/video/drift_video.mp4 (voice added afterwards by voice.py mix; no subtitles), a still of every
scene and VIDEO_SCRIPT.md. Curves, images and scores come from the twin or from reports/. The surface is a real AFM
image (data/afm/); every drift in the video is simulated.
"""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import replace
from pathlib import Path
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]  # this environment does not install the package

import manimpango
import numpy as np
from manim import (
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UP,
    Arrow,
    Circle,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    GrowArrow,
    ImageMobject,
    Line,
    ManimColor,
    Polygon,
    Rectangle,
    Scene,
    Square,
    Text,
    ValueTracker,
    VGroup,
    VMobject,
    always_redraw,
    interpolate_color,
    linear,
    smooth,
)
from PIL import Image as Pillow

from scripts import fair_test
from scripts.compare_models import base_model, setpoint_of
from scripts.run import fit_one_instrument, heating_plans
from thermal_drift_twin import images
from thermal_drift_twin import scan as sc
from thermal_drift_twin.instrument import textbook_twin
from thermal_drift_twin.paths import CONFIG, RESULTS
from thermal_drift_twin.rivals import Record
from thermal_drift_twin.surface import WHITE_NM, colour, surface_height
from thermal_drift_twin.thermal import HeatingProgramme

SECONDS = 116
CAPTIONS = os.environ.get("CAPTIONS", "no") == "yes"  # the spoken text at the bottom, for rehearsing
# Team One brand (docs/brand): paper and ink, one green for ours, ochre and slate for the other series
for _font in sorted((ROOT / "docs" / "brand" / "fonts").glob("*.ttf")):
    manimpango.register_font(str(_font))
FONT, SERIF, MONO = "Geist", "Newsreader 16pt 16pt", "Geist Mono"  # names as Pango lists them
# the Ink (dark) theme of the brand, for screens
PAPER, INK, SOFT, PALE, PANEL, RULE = "#0E110F", "#EEECE5", "#A2A8A3", "#6B716C", "#171B18", "#2C332E"
BLUE, ORANGE, GREEN, PURPLE = "#8FB0D6", "#D9A05B", "#5FAE82", "#A2A8A3"  # slate, ochre, green, muted
MARK = "#8FB0D6"  # stands out on the orange AFM colours

# name of the scene: (its section, the sentences spoken over it)
SECTIONS = ("Task", "Data", "Method", "Result")
SCRIPT = {
    "Problem": (
        "Task",
        [
            "Heat warps the images an atomic force microscope takes.",
            "It builds an image line by line, so if nothing moves, the image is true.",
            "But as it warms, parts expand, the surface slides, and the image warps.",
        ],
    ),
    "Distortion": (
        "Task",
        [
            "Steady drift shears the image.",
            "Drift that changes bends it.",
            "z drift adds a slope.",
            "Usually all three happen at once.",
        ],
    ),
    "Challenge": (
        "Task",
        [
            "The challenge is a digital twin that turns heating into drift, sensor readings and the warped image.",
        ],
    ),
    "Data": (
        "Data",
        [
            "With no real heating data, we simulated microscopes scanning a real AFM surface.",
            "One builds the model, and sixty hidden ones test it.",
        ],
    ),
    "Model": (
        "Method",
        [
            "Our twin splits the microscope into six parts that pass heat on, watched by four thermometers.",
            "The stage settles in minutes, but slow parts keep warming, so the drift goes on.",
        ],
    ),
    "Fit": (
        "Method",
        [
            "To fit the model to a microscope, scan once while it is cold and still.",
            "Then heat, keep scanning, and match each strip to that first scan to see how far the surface moved.",
            "Logged holder thermometers can also be used in the fit.",
        ],
    ),
    "Correction": (
        "Method",
        [
            "Knowing the drift, the twin can steer the tip during a scan,",
            "undo the warp in an image already taken,",
            "or merge scans along x and y into one clean image.",
        ],
    ),
    "Test": (
        "Result",
        [
            "To test it, we fit the twin to a hidden microscope and give it new heating.",
            "It predicts first, then we reveal the truth. The curves overlap.",
        ],
    ),
    "Plans": (
        "Result",
        [
            "You can also plan the heating on the twin before touching the microscope.",
            "Heating slowly helps, but heating fast and then waiting removes nearly all the warp.",
        ],
    ),
    "Score": (
        "Result",
        [
            "Our twin beats assuming constant drift on all sixty, typically by about a hundred times.",
            "These are simulations, so real microscopes will be harder.",
        ],
    ),
    "Checklist": (
        "Result",
        [
            "That covers the whole task, plus three ways to fix the image.",
            "All code is open and reproducible. Thank you.",
        ],
    ),
}
WEIGHT = lambda sentence: len(sentence.split()) + 1.5  # a short breath after every sentence
TOTAL = sum(WEIGHT(x) for _, lines in SCRIPT.values() for x in lines)
SECONDS_FOR = lambda sentence: WEIGHT(sentence) / TOTAL * SECONDS
# with a recorded voice (scripts/video/voice.py speak), each scene lasts exactly as long as its speech
SPOKEN = ROOT / "reports" / "video" / "voice" / "durations.json"
if SPOKEN.exists() and set(_spoken := json.loads(SPOKEN.read_text())) == set(SCRIPT):
    SCENE_OF = {x: name for name, (_, lines) in SCRIPT.items() for x in lines}
    SECONDS = sum(_spoken.values())
    SECONDS_FOR = lambda sentence: (
        WEIGHT(sentence) / sum(map(WEIGHT, SCRIPT[SCENE_OF[sentence]][1])) * _spoken[SCENE_OF[sentence]]
    )

# ---- results that are shown
PLAN = {name: HeatingProgramme(**p) for name, p in CONFIG["programmes"].items()}
EXAMPLE = textbook_twin(CONFIG)  # used to explain the model
RUN = EXAMPLE.run(PLAN["held_out"])
MIN = RUN["t"] / 60
SENSOR_T, SENSORS = EXAMPLE.read_sensors(RUN, np.random.default_rng(1))
VIDEO = RESULTS / "video"
NUMBERS = json.loads((RESULTS / "numbers.json").read_text())
EXAM = json.loads((RESULTS / "fair_test" / "seed_20261220" / "marks.json").read_text())  # the fresh test
OURS = "model fitted to images"
SCAN = CONFIG["scan"]
X, Y, WHEN = sc.raster(SCAN)
SURFACE = surface_height(X, Y)


# ---- small building blocks
def words(text, size=28, color=INK, weight="NORMAL", at=ORIGIN, edge=None, font=None):
    """Centred lines of text, drawn large and scaled down for even spacing. edge=LEFT puts the left end at `at`."""
    drawn = 96 if len(text) < 40 else 48  # Manim breaks long lines that are drawn very large
    label = VGroup()
    for n, row in enumerate(text.split("\n")):
        if row.strip():
            line = Text(row, font=font or FONT, font_size=drawn, color=color, weight=weight).scale(size / drawn)
            label.add(line.move_to(0.0155 * size * n * DOWN))
    label.move_to(at)
    return label if edge is None else label.next_to(at, -edge, buff=0)


def balanced(sentence):
    """Break a caption into lines of about equal length."""
    rows = int(np.ceil(len(sentence) / 84))
    return "\n".join(textwrap.wrap(sentence, int(len(sentence) / rows) + 6))


def scanned_image(moved, noise=0.0):
    """The real surface as recorded when it moves by `moved` [row, column, xyz] during the scan."""
    return surface_height(X - moved[..., 0], Y - moved[..., 1]) + moved[..., 2] + noise


def picture_of(pixels, size, at):
    picture = ImageMobject(np.dstack([pixels, np.full(pixels.shape[:2], 255, np.uint8)]))
    picture.set_resampling_algorithm(Pillow.Resampling.BICUBIC)
    picture.height = size
    return picture.move_to(at)


def photo(height_nm, size, at, low=0.0, high=WHITE_NM, rows=None):
    """A height map in AFM colours. With rows, only the lines recorded so far are drawn."""
    pixels = colour(height_nm, low, high)[::-1]  # row 0 of a scan is at the bottom
    if rows is not None:
        pixels[: len(pixels) - int(rows)] = 0
    for edge in (np.s_[0], np.s_[-1], np.s_[:, 0], np.s_[:, -1]):  # dark images need an outline on black
        pixels[edge] = 110
    return picture_of(pixels, size, at)


def frame_around(size, at, color=PALE, width=2):
    return Square(size, color=color, stroke_width=width).move_to(at)


class Plot(VGroup):
    """Plain axes with a title, and lines drawn in data units."""

    def __init__(self, at, width, height, title, xlim, ylim, xticks, yticks, xlabel="minutes"):
        super().__init__()
        self.corner, self.size = np.array([*at, 0.0]), (width, height)
        self.xlim, self.ylim = xlim, ylim
        for y in yticks:
            self.add(Line(self.point(xlim[0], y), self.point(xlim[1], y), color=RULE, stroke_width=1.5))
            self.add(words(f"{y:g}", 18, SOFT, at=self.point(xlim[0], y) + 0.1 * LEFT, edge=RIGHT))
        for x in xticks:
            self.add(words(f"{x:g}", 18, SOFT, at=self.point(x, ylim[0]) + 0.2 * DOWN))
        self.add(Line(self.point(xlim[0], ylim[0]), self.point(xlim[1], ylim[0]), color=PALE, stroke_width=2))
        self.add(words(xlabel, 19, SOFT, at=self.corner + [width / 2, -0.5, 0]))
        self.add(words(title, 23, at=self.corner + [0, height + 0.3, 0], edge=LEFT))

    def point(self, x, y):
        share = (x - self.xlim[0]) / np.ptp(self.xlim), (y - self.ylim[0]) / np.ptp(self.ylim)
        return self.corner + [self.size[0] * share[0], self.size[1] * share[1], 0]

    def curve(self, x, y, color, width=5, opacity=1.0):
        keep = np.unique(np.linspace(0, len(x) - 1, 300).astype(int))
        inside = keep[x[keep] <= self.xlim[1]]
        line = VMobject(color=color, stroke_width=width, stroke_opacity=opacity)
        return line.set_points_as_corners([self.point(a, b) for a, b in zip(x[inside], y[inside])])


def checkbox(size, at, ticked):
    box = Rectangle(width=size, height=size, stroke_width=2.5)
    box.set_stroke(GREEN if ticked else SOFT).set_fill(GREEN, 1 if ticked else 0).move_to(at)
    if not ticked:
        return VGroup(box)
    tick = VMobject(color=PAPER, stroke_width=13 * size)
    tick.set_points_as_corners([np.array([a, b, 0]) * size + at for a, b in ((-0.25, 0), (-0.07, -0.2), (0.28, 0.22))])
    return VGroup(box, tick)


def guide(current):
    """The four sections along the top, the current one bright."""
    row = VGroup()
    for n, (name, x) in enumerate(zip(SECTIONS, (-5.4, -1.8, 1.8, 5.4))):
        bright = name == current
        label = f"{n + 1:02d} — {name.upper()}"
        row.add(words(label, 19, INK if bright else PALE, "MEDIUM" if bright else "NORMAL", at=[x, 3.75, 0], font=MONO))
        if bright:
            row.add(Line([x - 1.0, 3.55, 0], [x + 1.0, 3.55, 0], color=GREEN, stroke_width=3))
    return row


class Narrated(Scene):
    """A scene whose sentences set the clock. `spoken(i, ...)` shows sentence i and fills its time."""

    def setup(self):
        self.camera.background_color = PAPER
        section, self.lines = SCRIPT[type(self).__name__]
        self.add(guide(section))
        self.caption = VGroup()

    def title(self, text):
        self.add(words(text, 46, at=2.95 * UP, font=SERIF))

    def spoken(self, i, *steps):
        """steps: (seconds, animations...) played in order; whatever is left of the sentence is a pause.

        An animation may be given as a function, so that it is made only when its turn comes.
        """
        self.remove(self.caption)
        self.caption = words(balanced(self.lines[i]), 25, SOFT, at=3.45 * DOWN)
        if CAPTIONS:
            self.add(self.caption)
        left = SECONDS_FOR(self.lines[i])
        pace = min(1, (left - 0.1) / max(sum(step[0] for step in steps), 0.1))
        for seconds, *animations in steps:
            seconds *= pace

            self.play(*[a() if isinstance(a, FunctionType) else a for a in animations], run_time=seconds)
            left -= seconds
        self.wait(left)


# ---- illustration of the scan: the movement here is chosen to be easy to see
SLIDE_NM, LIFT_NM = np.array([330.0, 260.0]), 110.0
SO_FAR = lambda share: np.asarray(share) ** 1.4  # slow at first, then faster, as when heating starts
ROW_SHARE = (np.arange(256)[:, None] + 0.5) / 256


def recorded(slide=1.0, lift=0.0, up=1.0, power=1.4):
    """What the microscope records if the surface slides and lifts this much (1 = fully) during the scan.

    up: share of the movement across the scan lines. power: 1 is constant speed, more means that it speeds up.
    """
    moved = ROW_SHARE**power
    flat = surface_height(X - slide * SLIDE_NM[0] * moved, Y - slide * up * SLIDE_NM[1] * moved)
    return flat + lift * LIFT_NM * moved


WIDE = np.meshgrid(np.linspace(-300, 2300, 420), np.linspace(-300, 2300, 420))


def sample_under_frame(share, size, at):
    """The sample seen from above, after it has slid; the scan frame stays where it is."""
    dx, dy = SLIDE_NM * SO_FAR(share)
    return photo(surface_height(WIDE[0] - dx, WIDE[1] - dy), size, at)


PARTICLE = np.array([1490.0, 540.0])  # a bright copper particle to follow


class Problem(Narrated):
    def construct(self):
        wide, small = 4.5, 4.5 * 2000 / 2600
        here, there = np.array([-3.5, -0.1, 0]), np.array([3.5, -0.1, 0])
        to_panel = lambda x, y: here + np.array([x - 1000, y - 1000, 0]) * wide / 2600
        hill = PARTICLE
        scanned, slid = ValueTracker(0), ValueTracker(0)

        sample = always_redraw(lambda: sample_under_frame(slid.get_value(), wide, here))
        area = frame_around(small, here, MARK, 5)
        paper = frame_around(small, there)
        image = always_redraw(
            lambda: photo(recorded(1.0 if slid.get_value() else 0.0), small, there, rows=256 * scanned.get_value())
        )

        def tip():
            share = scanned.get_value()
            y = -small / 2 + small * share
            sweep = small / 2 * (2 * abs((share * 14) % 2 - 1) - 1)
            marks = VGroup()
            for centre in (here, there):
                marks.add(Line(centre + [-small / 2, y, 0], centre + [small / 2, y, 0], color=MARK, stroke_width=3))
            return marks.add(Dot(here + [sweep, y, 0], radius=0.11, color=MARK))

        needle = always_redraw(tip)
        heading = words("The surface is still", 40, weight="BOLD", at=3.05 * UP)
        self.add(sample, area, paper, heading)
        self.add(words("surface", 26, at=here + 2.55 * UP))
        self.add(words("simulated image", 26, at=there + 2.55 * UP))
        self.spoken(0)
        self.add(image, needle)
        self.bring_to_front(paper)
        first = SECONDS_FOR(self.lines[1])
        self.spoken(1, (min(2.2, 0.75 * first), scanned.animate(rate_func=linear).set_value(1)))

        # second scan: the surface slides up and to the right under the fixed frame
        self.remove(heading)
        self.add(words("The surface slides while it is scanned", 40, weight="BOLD", at=3.05 * UP))
        scanned.set_value(0)
        slid.set_value(1e-6)
        start = to_panel(*hill)
        ghost = Circle(0.22, color=INK, stroke_width=6).move_to(start)
        trail = always_redraw(
            lambda: Arrow(
                start,
                to_panel(*(hill + SLIDE_NM * SO_FAR(slid.get_value()))) + 1e-3 * RIGHT,
                buff=0,
                color=INK,
                stroke_width=9,
                max_tip_length_to_length_ratio=0.35,
            )
        )
        self.add(ghost, trail)
        second = SECONDS_FOR(self.lines[2])
        both = [v.animate(rate_func=linear).set_value(1) for v in (scanned, slid)]
        self.spoken(2, (min(2.6, 0.85 * second), *both))


def warm_color(kelvin):
    shades = [ManimColor(c) for c in ("#1E231F", "#5A4426", "#9C7036", "#D9A05B")]  # dark to ochre
    at = min(max(kelvin, 0) / 60, 0.999) * 3
    return interpolate_color(shades[int(at)], shades[int(at) + 1], at % 1)


BODIES = EXAMPLE.network.bodies
SENSOR_COLOURS = (ORANGE, BLUE, PURPLE, GREEN)
GROWTH = 1 / 4500  # drawing units per nm: the expansion is drawn about 1000 times too large, or nobody could see it


def microscope(second, at, scale, run=RUN, grow=0.0, sensors=False):
    """The six parts, coloured by temperature. With grow, they also move as far as their warming pushes them."""
    warm = run["temperatures"][int(second)]
    push = {part: warm[n] * EXAMPLE.drift[n] * GROWTH * grow for n, part in enumerate(BODIES)}
    place = lambda x, y: np.array([at[0] + scale * x, at[1] + scale * y, 0])
    pieces = VGroup()

    def block(part, x, y, w, h):
        piece = Rectangle(width=scale * w, height=scale * h, color=INK, stroke_width=1.5)
        pieces.add(piece.set_fill(warm_color(warm[BODIES.index(part)]), 1).move_to(place(x + w / 2, y + h / 2)))

    lifted = -push["frame"][2]  # a warm frame carries the tip up
    block("frame", 0, 0, 10, 0.7)
    block("frame", 0, 0.7, 1, 7.5 + lifted)
    block("frame", 0, 8.2 + lifted, 6.2, 0.8)
    down = push["tip_mount"][2]
    block("tip_mount", 4.6, 6.7 + lifted - down, 1.4, 1.5 + down)
    y, x = 0.7, 0.0
    for part, left, width, height in (
        ("scanner", 4.6, 2.8, 1.7),
        ("holder", 3.8, 4.4, 1.5),
        ("stage", 4.1, 3.8, 0.6),
        ("sample", 4.6, 2.8, 0.35),
    ):
        x += push[part][0]
        block(part, left + x, y, width, height + push[part][2])
        if part == "holder" and sensors:
            spots = [
                (0.92, SENSOR_COLOURS[0]),
                (0.65, SENSOR_COLOURS[1]),
                (0.38, SENSOR_COLOURS[2]),
                (0.1, SENSOR_COLOURS[3]),
            ]
            for share, color in spots:
                pieces.add(
                    Dot(
                        place(left + x + width - 0.35, y + share * (height + push[part][2])),
                        radius=0.2 * scale,
                        color=color,
                    )
                )
        y += height + push[part][2]
    tip = lifted - down
    pieces.add(Line(place(5.9, 6.75 + tip), place(7.15, 6.25 + tip), color=INK, stroke_width=12 * scale))
    point = [place(7.0, 6.25 + tip), place(7.3, 6.25 + tip), place(7.15, 5.7 + tip)]
    return pieces.add(Polygon(*point, color=INK, fill_color=INK, fill_opacity=1, stroke_width=1))


def grown(plot, t, values, colours, second):
    """Curves drawn up to this moment, with a dot at the end."""
    upto = max(int(second), 2)
    group = VGroup()
    for column, color in zip(values.T, colours):
        group.add(
            plot.curve(t[:upto] / 60, column[:upto], color, 6),
            Dot(plot.point(t[upto - 1] / 60, column[upto - 1]), color=color),
        )
    return group


def bare_plot(at, width, height, xlim, ylim):
    return Plot(at, width, height, " ", xlim, ylim, (), (), " ")


class Challenge(Narrated):
    def construct(self):
        plan = Plot((-6.6, -0.6), 2.6, 1.8, " ", (0, 60), (0, 60), (), (), " ")
        self.add(words("heating programme", 26, weight="BOLD", at=[-5.3, 1.9, 0]), plan)
        twin = VGroup(
            Rectangle(width=2.6, height=1.5, color=GREEN, stroke_width=4).move_to([-1.2, 0.3, 0]),
            words("digital\ntwin", 32, weight="BOLD", at=[-1.2, 0.3, 0]),
        )
        arrows = [Arrow([-3.75, 0.3, 0], [-2.65, 0.3, 0], color=SOFT, buff=0)]
        arrows += [Arrow([0.2, 0.3, 0], [1.25, y, 0], color=SOFT, buff=0) for y in (1.6, 0.3, -1.0)]
        drift = Plot((1.6, 1.1), 2.2, 1.0, " ", (0, 60), (-160, 700), (), (), " ")
        felt = Plot((1.6, -0.2), 2.2, 1.0, " ", (0, 60), (0, 36), (), (), " ")
        outputs = VGroup(
            drift,
            grown(drift, RUN["t"], RUN["displacement_nm"] * [1, 1, 0.1], (BLUE, PURPLE, INK), 3599),
            felt,
            VGroup(*[felt.curve(SENSOR_T / 60, SENSORS[:, n], c, 3) for n, c in enumerate(SENSOR_COLOURS)]),
            words("x, y, z drift", 22, at=[4.4, 1.6, 0], edge=LEFT),
            words("4 sensors", 22, at=[4.4, 0.3, 0], edge=LEFT),
            words("distorted image", 22, at=[4.4, -1.0, 0], edge=LEFT),
        )
        picture = photo(recorded(1.0, 0.6, 0.0, 1.8), 1.1, [2.7, -1.0, 0], high=WHITE_NM + 0.6 * LIFT_NM)
        heat = plan.curve(MIN, RUN["setpoint"], ORANGE, 6)
        self.spoken(
            0,
            (1.2, Create(heat)),
            (0.5, GrowArrow(arrows[0]), FadeIn(twin)),
            (0.6, *map(GrowArrow, arrows[1:])),
            (0.8, FadeIn(outputs), FadeIn(picture)),
        )


KINDS = {"like our model": BLUE, "heat spreads gradually": GREEN, "wired at random": ORANGE}


class Data(Narrated):
    def construct(self):
        left = np.array([-4.4, -0.2, 0])
        self.add(words("surface", 30, weight="BOLD", at=left + 2.3 * UP))
        self.spoken(0, (0.8, FadeIn(photo(SURFACE, 3.6, left))))
        builder = Square(0.9, color=INK, stroke_width=3).set_fill(PANEL, 1).move_to([0.6, 0.6, 0])
        built = VGroup(
            builder,
            words("1", 30, weight="BOLD", at=[0.6, 0.6, 0]),
            words("to build\nthe model", 22, SOFT, at=[0.6, -0.6, 0]),
        )
        hidden = VGroup()
        for n in range(60):
            colour = list(KINDS.values())[n // 20]
            block = Square(0.32, stroke_width=0).set_fill(colour, 0.9)
            hidden.add(block.move_to([2.35 + 0.4 * (n % 10), 1.45 - 0.42 * (n // 10), 0]))
        legend = VGroup(
            *[
                words(name, 19, colour, "BOLD", at=[2.2, -1.35 - 0.38 * k, 0], edge=LEFT)
                for k, (name, colour) in enumerate(KINDS.items())
            ]
        )
        self.add(words("simulated microscopes", 30, weight="BOLD", at=[3.3, 2.3, 0]))
        self.add(words("60 hidden, to test", 22, SOFT, at=[4.15, 1.95, 0]))
        self.spoken(1, (0.6, FadeIn(built)), (1.2, FadeIn(hidden, lag_ratio=0.05)), (0.5, FadeIn(legend)))


class Model(Narrated):
    def construct(self):
        heads = ("heating", "microscope", "drift", "image")
        middles = (-5.25, -1.75, 1.85, 5.35)
        self.add(*[words(head, 30, weight="BOLD", at=[x, 2.55, 0]) for head, x in zip(heads, middles)])
        self.add(*[Arrow([x - 0.22, 0.2, 0], [x + 0.28, 0.2, 0], color=SOFT, buff=0) for x in (-3.65, 0.0, 3.55)])
        t, end = RUN["t"], 60.0
        heat = Plot((-6.55, -1.0), 2.9, 2.6, " ", (0, end), (0, 60), (0, 30, 60), (0, 30, 60), "minutes")
        drift = Plot((0.45, -1.0), 2.9, 2.6, " ", (0, end), (-160, 720), (0, 30, 60), (), "minutes")
        second, sensors = ValueTracker(0), ValueTracker(1)  # the four thermometers show from the start
        moved = RUN["displacement_nm"] * [1, 1, 0.1]
        every = SENSOR_T[1] - SENSOR_T[0]

        def chain():
            now = second.get_value()
            group = VGroup(grown(heat, t, RUN["setpoint"][:, None], (ORANGE,), now))
            if sensors.get_value() > 0:
                count = max(int(now / every), 2)
                for n, shade in enumerate(SENSOR_COLOURS):
                    line = heat.curve(SENSOR_T[:count] / 60, SENSORS[:count, n], shade, 4)
                    group.add(line.set_stroke(opacity=sensors.get_value()))
            group.add(microscope(now, (-3.2, -1.0), 0.3, RUN, 0.8, sensors=sensors.get_value() > 0))
            return group.add(grown(drift, t, moved, (BLUE, PURPLE, INK), now))

        def image():
            x, _, z = RUN["displacement_nm"][int(second.get_value())]
            high = WHITE_NM + LIFT_NM * z / 5200
            return photo(recorded(x / 450, z / 5200, 0.0, 1.8), 2.6, [5.35, 0.25, 0], high=high)

        # the heater is on from time 0 until the hold ends; cooling follows
        heater_off = PLAN["held_out"].corner_times_s()[2] / 60
        low, high = drift.point(0, drift.ylim[0]), drift.point(heater_off, drift.ylim[1])
        band = Rectangle(width=high[0] - low[0], height=high[1] - low[1], stroke_width=0)
        band.set_fill(ORANGE, 0.22).move_to((low + high) / 2)
        label = words("heating", 19, ORANGE, "BOLD", at=drift.point(heater_off / 2, 640))
        self.add(band, label, heat, drift, always_redraw(chain), always_redraw(image))
        go = lambda to: lambda: second.animate(rate_func=linear).set_value(to)
        names = VGroup(
            words("x", 22, BLUE, "BOLD", at=drift.point(40, 660), edge=LEFT),
            words("z", 22, INK, "BOLD", at=drift.point(40, 560), edge=LEFT),
            words("y", 22, PURPLE, "BOLD", at=drift.point(40, 460), edge=LEFT),
        )
        self.add(names)  # x, z, y labelled from the start
        self.spoken(0, (5.5, go(1235)))
        self.spoken(1, (4.0, go(3500)))


class Distortion(Narrated):
    def construct(self):
        size, middles = 2.35, (-2.8, 0.0, 2.8, 5.65)
        shear, bend, slope = ValueTracker(0), ValueTracker(0), ValueTracker(0)

        def line(at, amount, power):
            y = np.linspace(0, 1, 60)
            x = (870 + amount * SLIDE_NM[0] * y**power) / 2000
            curve = VMobject(color=MARK, stroke_width=5)
            return curve.set_points_as_corners(np.array([at, 0, 0]) + size * np.c_[x - 0.5, y - 0.5, 0 * y])

        def panel(at, amount, power, lift):
            high = WHITE_NM + LIFT_NM * lift()
            return photo(recorded(amount(), lift(), 0.0, power), size, [at, 0, 0], high=high)

        a, b, c = shear.get_value, bend.get_value, slope.get_value
        none = lambda: 0.0
        cases = [(middles[0], a, 1.0, none), (middles[1], b, 2.8, none), (middles[2], none, 1.0, c)]
        names = ("shear", "bend", "slope", "all three")
        labels = [words(name, 30, weight="BOLD", at=[x, 1.65, 0]) for name, x in zip(names, middles)]
        self.add(photo(SURFACE, size, [-5.85, 0, 0]), line(-5.85, 0, 1.0))
        self.add(words("true", 30, weight="BOLD", at=[-5.85, 1.65, 0]))
        grow = lambda tracker: lambda: tracker.animate(rate_func=smooth).set_value(1)
        for n, ((at, amount, power, lift), tracker) in enumerate(zip(cases, (shear, bend, slope))):
            self.add(always_redraw(lambda at=at, amount=amount, power=power, lift=lift: panel(at, amount, power, lift)))
            if n < 2:
                self.add(always_redraw(lambda at=at, amount=amount, power=power: line(at, amount(), power)))
            else:
                self.add(line(at, 0, 1.0))
            self.add(labels[n])
            self.spoken(n, (1.6, grow(tracker)))
        stack = ValueTracker(0)

        def stacked():
            share, rows = stack.get_value(), ROW_SHARE
            moved = 0.5 * SLIDE_NM[0] * (rows + rows**2.8) * share
            height = surface_height(X - moved, Y) + share * LIFT_NM * rows
            return photo(height, size, [middles[3], 0, 0], high=WHITE_NM + LIFT_NM * share)

        plus = [words(sign, 44, weight="BOLD", at=[x, 0, 0]) for sign, x in (("+", -1.4), ("+", 1.4), ("=", 4.22))]
        self.add(always_redraw(stacked), labels[3], *plus)
        self.spoken(3, (1.8, lambda: stack.animate(rate_func=smooth).set_value(1)))


def calibrated(instrument, seed=1):
    """The reference image, the scans taken while heating, the drift read from them, and the model fitted to it."""
    rng, axis, still = np.random.default_rng(seed), fair_test.REFERENCE_AXIS, lambda t: np.zeros((*np.shape(t), 3))
    take = lambda x, y, time, drift: images.record(surface_height, x, y, time, drift, rng, SCAN["height_noise_nm"])
    wide = np.meshgrid(axis, axis)
    reference = take(*wide, 0 * wide[0], still)
    t, setpoint = setpoint_of([fair_test.SETUP])
    drift = fair_test.at_times(t, instrument.run_setpoint(t, setpoint)["displacement_nm"])
    x, y, time = images.raster(SCAN)
    scans = [(x, y, time + k * 256, take(x, y, time + k * 256, drift)) for k in range(int(t[-1] // 256))]
    seen_t, seen, _ = images.drift_from_images(images.Reference(axis, reference), scans)
    model = replace(base_model(), track_error_nm=fair_test.IMAGE_ERROR_NM, use_sensors=False)
    fitted = model.fitted(Record(t, setpoint, np.zeros((1, 4)), seen_t.astype(int), seen))
    return reference, scans, seen_t, seen, fitted


class Fit(Narrated):
    def construct(self):
        instrument, _, _ = fit_one_instrument(CONFIG, PLAN["setup"], CONFIG["run"]["seed"])
        reference, scans, seen_t, seen, _ = calibrated(instrument)
        left, middle, wide = np.array([-4.85, -0.25, 0]), np.array([-0.95, -0.25, 0]), 3.6
        nm = wide / 3600
        self.add(words("reference: cold, still", 26, weight="BOLD", at=left + 2.3 * UP))
        picture = photo(reference, wide, left)
        self.spoken(0, (0.8, FadeIn(picture)))

        now = ValueTracker(0)
        strip = lambda: min(int(now.get_value()), len(seen_t) - 1)

        def heated():
            return photo(sc.level_lines(scans[strip() // 16][3]) + 36, 2000 * nm * 1.35, middle)

        def marks():
            k = strip()
            row = (k % 16 + 0.5) / 16 * 2000
            x, y = (1000 - seen[k, 0] - 1000) * nm, (row - seen[k, 1] - 1000) * nm
            found = Rectangle(width=2000 * nm, height=125 * nm, color=MARK, stroke_width=4).move_to(left + [x, y, 0])
            zoom = 1.35 * nm
            here = Rectangle(width=2000 * zoom, height=125 * zoom, color=MARK, stroke_width=4)
            here.move_to(middle + [0, (row - 1000) * zoom, 0])
            link = Line(here.get_left(), found.get_right(), color=MARK, stroke_width=3)
            return VGroup(
                found, here, link, words(f"after {seen_t[k] / 60:.0f} min", 20, SOFT, at=middle + 1.65 * DOWN)
            )

        plot = Plot((2.2, -1.85), 4.3, 3.2, "", (0, 110), (-100, 600), (0, 50, 100), (0, 200, 400, 600))

        def dots():
            shown = np.arange(len(seen_t)) <= strip()
            group = VGroup()
            for axis, color in ((0, BLUE), (1, ORANGE)):
                line = plot.curve(seen_t[: max(shown.sum(), 2)] / 60, seen[: max(shown.sum(), 2), axis], color, 6)
                group.add(line)
            return group

        self.add(words("scan while heating", 26, weight="BOLD", at=middle + 2.3 * UP))
        self.add(words("drift, nm", 28, weight="BOLD", at=[4.35, 2.05, 0]), plot)
        self.add(
            words("x", 24, BLUE, "BOLD", at=plot.point(30, 560)), words("y", 24, ORANGE, "BOLD", at=plot.point(30, 60))
        )
        self.add(always_redraw(heated), always_redraw(marks), always_redraw(dots))
        last = SECONDS_FOR(self.lines[1])
        self.spoken(1, (0.9 * last, now.animate(rate_func=linear).set_value(len(seen_t))))
        note = words("optional: fit to the thermometers too", 22, SOFT, at=[0, -2.75, 0])
        self.spoken(2, (0.5, FadeIn(note)))


def typical_case():
    """The microscope of the blind exam whose height error is in the middle of all 60: (plan, truth, prediction)."""
    errors = [row["sideways_height_nm"][OURS][1] for row in EXAM["rows"]]
    number = int(np.argsort(errors)[len(errors) // 2])
    instrument, plan, _ = fair_test.draw(EXAM["seed"], number, None)
    t, setpoint = setpoint_of([plan])
    truth = instrument.run_setpoint(t, setpoint)["displacement_nm"][:, 2]
    locked = np.load(RESULTS / "fair_test" / f"seed_{EXAM['seed']}" / "predictions.npz")[f"{number}|{OURS}"][:, 2]
    return plan, t / 60, truth, np.interp(t, t[:: fair_test.KEEP_EVERY_S], locked), errors[number]


class Test(Narrated):
    def construct(self):
        plan, minutes, truth, locked, _ = typical_case()
        end, top = int(minutes[-1]), 1000 * np.ceil(truth.max() / 1000)
        t = minutes * 60
        _, setpoint = setpoint_of([plan])
        heat = Plot((-6.2, -1.9), 4.4, 3.6, " ", (0, end), (0, 60), (0, 60, 120), (0, 30, 60))
        drift = Plot((1.3, -1.9), 5.0, 3.6, " ", (0, end), (0, top), (0, 60, 120), (0, 2000, 4000))
        self.add(words("blind test: a hidden microscope, fitted from its own scans", 24, SOFT, at=[0, 3.1, 0]))
        self.add(words("new heating plan, °C", 30, weight="BOLD", at=[-4.0, 2.3, 0]), heat)
        second = ValueTracker(0)
        self.add(always_redraw(lambda: grown(heat, t, setpoint[:, None], (ORANGE,), second.get_value())))
        first = SECONDS_FOR(self.lines[0])
        go = lambda tracker: lambda: tracker.animate(rate_func=linear).set_value(len(t) - 1)
        self.spoken(0, (0.85 * first, go(second)))
        guess, real = ValueTracker(0), ValueTracker(0)
        self.add(words("z drift, nm", 30, weight="BOLD", at=[3.8, 2.3, 0]), drift)
        self.add(Arrow([-1.3, 0.0, 0], [0.2, 0.0, 0], color=SOFT, buff=0))
        ours = lambda: drift.curve(minutes[: max(int(guess.get_value()), 2)], locked, BLUE, 5)
        band = lambda: drift.curve(minutes[: max(int(real.get_value()), 2)], truth, ORANGE, 16, 0.5)
        self.add(always_redraw(band), always_redraw(ours))
        last = SECONDS_FOR(self.lines[1])
        told = words("prediction", 28, BLUE, "BOLD", at=drift.point(0.82 * end, 0.8 * top))
        shown = words("truth", 28, ORANGE, "BOLD", at=drift.point(0.82 * end, 0.66 * top))
        self.spoken(1, (0.35 * last, go(guess), FadeIn(told)), (0.3 * last, go(real), FadeIn(shown)))


class Plans(Narrated):
    def construct(self):
        _, twin, _ = fit_one_instrument(CONFIG, PLAN["setup"], CONFIG["run"]["seed"])
        wait = NUMBERS["minutes_to_wait_for_sideways_drift_below_limit"]["20.0"]
        plans = heating_plans(CONFIG, twin, wait)
        fast, slow = plans[0][2]["height_nm"], plans[1][2]["height_nm"]
        assert wait == 41 and round(1 - slow / fast, 2) == 0.68  # the spoken text: "two thirds", "41 minutes"
        shown = []
        self.add(
            words("plan the heating: the image each plan gives, predicted before heating", 24, SOFT, at=[0, 3.1, 0])
        )
        for n, (name, (_, _, r)) in enumerate(zip(("heat fast", "heat slowly", "heat fast, then wait"), plans)):
            at = np.array([-4.6 + 4.6 * n, -0.1, 0])
            image = scanned_image(r["moved"])
            low, high = np.percentile(image, [0.5, 99.5])
            number = words(f"{r['height_nm']:.0f} nm drift", 30, ORANGE, "BOLD", at=at + 2.2 * DOWN)
            shown.append(
                (
                    0.6,
                    FadeIn(photo(image, 3.4, at, low, high)),
                    FadeIn(words(name, 30, weight="BOLD", at=at + 2.2 * UP)),
                    FadeIn(number),
                )
            )
        self.spoken(0, shown[0], shown[1])
        self.spoken(1, shown[2])


class Correction(Narrated):
    def construct(self):
        instrument, _, _ = fit_one_instrument(CONFIG, PLAN["setup"], CONFIG["run"]["seed"])
        twin = calibrated(instrument)[-1]
        t, setpoint = setpoint_of([tuple(CONFIG["programmes"]["held_out"].values())])
        real, forecast = instrument.run_setpoint(t, setpoint)["displacement_nm"], twin.predict(t, setpoint)
        start, nm = 60 * SCAN["start_min"]["during heating"], 1.42 / 1000
        inside = lambda moved: sc.displacement_during_scan(t, moved, start, WHEN)
        true, guess = inside(real), inside(forecast)
        bent = sc.level_lines(scanned_image(true))
        low, high = np.percentile(sc.level_lines(SURFACE), [0.5, 99.5])
        middles = [np.array([x, -0.1, 0]) for x in (-4.6, 0.0, 4.6)]
        names = [
            words(name, 30, weight="BOLD", at=at + 2.3 * UP)
            for name, at in zip(("steer", "undo", "merge x and y scans"), middles)
        ]
        grey = lambda measured, pixels: np.where(measured[..., None], pixels, [44, 51, 46]).astype(np.uint8)  # RULE
        turn = lambda tracker: lambda: tracker.animate(rate_func=smooth).set_value(1)

        steer = ValueTracker(0)
        steered = lambda: sc.level_lines(scanned_image(true - steer.get_value() * guess))
        self.add(always_redraw(lambda: photo(steered(), 2000 * nm, middles[0], low, high)), names[0])
        self.spoken(0, (0.6, FadeIn(names[0])), (1.8, turn(steer)))

        undo = ValueTracker(0)

        def repaired():
            _, _, height = sc.undistort(SCAN, bent, undo.get_value() * guess * [1, 1, 0])
            measured = np.isfinite(height)
            pixels = grey(measured, colour(np.where(measured, height, 0), low, high))
            return picture_of(pixels[::-1], height.shape[0] * SCAN["size_nm"] / SCAN["pixels"] * nm, middles[1])

        self.add(always_redraw(repaired), names[1])
        self.spoken(1, (0.5, FadeIn(names[1])), (1.8, turn(undo)))

        # two scans in a row during the hold, with lines along x and along y
        rng, views = np.random.default_rng(2), list(fair_test.pair_times(8 * 60.0))
        moved, start = fair_test.at_times(t, real), fair_test.at_times(t, forecast)
        pair = [
            (images.record(surface_height, x, y, when, moved, rng, SCAN["height_noise_nm"]), when, way)
            for x, y, when, way in views
        ]
        drifts, (_, after) = images.agree(SCAN, pair, [start, start])
        assert after < fair_test.TRUST_NM
        merged = images.merge(SCAN, pair, drifts, 400.0)
        measured = np.isfinite(merged)
        result = grey(measured, colour(np.where(measured, merged - np.nanmedian(merged) + 36, 0)))
        raw = [sc.remove_slope(pair[0][0]), sc.remove_slope(pair[1][0]).T]
        side = 2000 * nm
        first, second = (
            photo(h - np.median(h) + 36, 0.62 * side, middles[2] + offset)
            for h, offset in zip(raw, (np.array([-0.55, 0.6, 0]), np.array([0.55, -0.6, 0])))
        )
        goal = picture_of(result[::-1], 2800 * nm, middles[2])
        self.add(names[2], first, second)
        self.spoken(
            2,
            (0.9, FadeIn(names[2])),
            (1.0, first.animate.move_to(middles[2]), second.animate.move_to(middles[2])),
            (0.6, FadeOut(first), FadeOut(second), FadeIn(goal)),
        )


class Score(Narrated):
    def construct(self):
        self.add(words("z drift left in one scan, nm", 30, weight="BOLD", at=2.85 * UP))
        self.add(words("each dot: one hidden microscope (simulated)", 22, SOFT, at=2.4 * UP))
        rows = EXAM["rows"]
        height = lambda row, method: row["sideways_height_nm"][method][1]
        left, right, low, high = -2.5, 6.2, -1.0, 3.3  # x positions of 10^low and 10^high nm
        place = lambda nm: left + (np.log10(max(nm, 10**low)) - low) / (high - low) * (right - left)
        bottom = -2.2
        axis = VGroup(Line([left, bottom, 0], [right, bottom, 0], color=PALE, stroke_width=3))
        for value in (0.1, 1, 10, 100, 1000):
            axis.add(Line([place(value), bottom, 0], [place(value), bottom + 0.12, 0], color=PALE, stroke_width=3))
            axis.add(words(f"{value:g}", 22, SOFT, at=[place(value), bottom - 0.3, 0]))
        self.add(axis)
        theirs, ours = VGroup(), VGroup()
        for k, (kind, shade) in enumerate(KINDS.items()):
            y = 1.3 - 1.1 * k
            self.add(words(kind, 22, shade, "BOLD", at=[left - 0.3, y, 0], edge=RIGHT))
            mine = [row for row in rows if row["kind"] == kind]
            for n, row in enumerate(mine):
                wobble = 0.22 * ((n % 5) - 2) / 2
                theirs.add(Dot([place(height(row, "constant speed")), y + wobble, 0], 0.07, color=PALE))
                ours.add(Dot([place(height(row, OURS)), y + wobble, 0], 0.07, color=shade))
        key = VGroup(
            Dot([-6.2, -3.05, 0], 0.08, color=PALE),
            words("constant drift", 22, SOFT, at=[-6.0, -3.05, 0], edge=LEFT),
            Dot([-3.4, -3.05, 0], 0.08, color=INK),
            words("our model", 22, INK, at=[-3.2, -3.05, 0], edge=LEFT),
        )
        better = sum(height(row, OURS) < height(row, "constant speed") for row in rows)
        verdict = words(f"our model better on {better} of {len(rows)}", 26, GREEN, "BOLD", at=[3.0, -3.05, 0])
        typical = lambda method: float(np.median([height(row, method) for row in rows]))
        worst = max(height(row, OURS) for row in rows)
        assert round(typical("constant speed")) == 353 and typical(OURS) < 3 and round(worst) == 117  # the spoken text
        assert better == 60
        self.spoken(0, (0.8, FadeIn(theirs), FadeIn(key[:2])), (0.8, FadeIn(ours), FadeIn(key[2:])))
        self.spoken(1, (0.6, FadeIn(verdict)))


class Checklist(Narrated):
    def construct(self):
        self.add(words("What the task asked for", 40, at=2.85 * UP, font=SERIF))
        logo = ImageMobject(str(ROOT / "docs" / "brand" / "team-one-logo-dark.png")).set(height=1.15)
        self.add(logo.move_to([6.0, 2.6, 0]))
        items = (
            "Temperatures, sensor readings and x, y, z drift over time",
            "True and distorted images, side by side",
            "A second run, with heating the model has not seen",
            "How heating speed and hold time change the drift and the image",
            "Extra: the model fitted from images, and three ways to correct an image",
        )
        rows = []
        for n, text in enumerate(items):
            y = 1.7 - 0.8 * n
            colour = GREEN if n < 4 else BLUE
            rows.append(
                VGroup(
                    checkbox(0.42, np.array([-5.3, y, 0]), True),
                    words(text, 25, colour if n == 4 else INK, at=[-4.85, y, 0], edge=LEFT),
                )
            )
        credit = "Surface: AFM image by Dr Anatoly, Wikimedia Commons, CC BY 4.0, adapted"
        self.add(words("github.com/TEAM-ONE-AI/afm-thermal-drift-twin", 24, GREEN, at=2.1 * DOWN, font=MONO))
        self.add(words(credit, 16, SOFT, at=2.95 * DOWN))  # above the spoken text
        self.spoken(0, *[(0.45, FadeIn(row, shift=0.2 * RIGHT)) for row in rows])
        closing = words("All code is open and reproducible. Thank you.", 30, weight="BOLD", at=3.5 * DOWN)
        self.spoken(1, (0.6, FadeIn(closing)))  # said and shown over the finished slide


def write_script():
    clock = lambda seconds: f"{int(seconds) // 60}:{int(seconds) % 60:02d}"
    total = sum(len(x.split()) for _, lines in SCRIPT.values() for x in lines)
    page = [
        "# Video script",
        "",
        f"{total} spoken words, {clock(SECONDS)} at a calm pace.",
        "Written by `scripts/video/explainer.py`; change the text there.",
        "",
    ]
    now = 0.0
    for number, (name, (_, lines)) in enumerate(SCRIPT.items(), 1):
        page += [
            f"## {clock(now)} {name}",
            "",
            " ".join(lines),
            "",
            f"Graphic: `reports/video/scene_{number:02d}.png`",
            "",
        ]
        now += sum(map(SECONDS_FOR, lines))
    (VIDEO / "VIDEO_SCRIPT.md").write_text("\n".join(page))
    return total


def film(media, quality, captions, name):
    """Render every scene at once in its own process and join them. Returns the clips."""
    command = [sys.executable, "-W", "ignore", "-m", "manim", quality, "--disable_caching", "-v", "ERROR"]
    command += ["--progress_bar", "none", "--media_dir"]
    settings = os.environ | {"CAPTIONS": captions}
    jobs = [subprocess.Popen([*command, f"{media}/{scene}", __file__, scene], env=settings) for scene in SCRIPT]
    if any([job.wait() for job in jobs]):
        raise RuntimeError("a scene failed to render")
    clips = [next(Path(media, scene).glob(f"videos/explainer/*/{scene}.mp4")) for scene in SCRIPT]
    parts = Path(media) / "parts.txt"
    parts.write_text("".join(f"file '{clip}'\n" for clip in clips))
    joined = [*FFMPEG, "-f", "concat", "-safe", "0", "-i", str(parts), "-c", "copy", str(VIDEO / name)]
    subprocess.run(joined, check=True)
    return clips


FFMPEG = ["ffmpeg", "-y", "-loglevel", "error"]


def main(media, quality="-qh"):
    """Two films, with and without the spoken text, and the last picture of each scene."""
    folder = VIDEO
    folder.mkdir(exist_ok=True)
    clips = film(f"{media}/clean", quality, "no", "drift_video.mp4")
    for number, clip in enumerate(clips, 1):
        still = str(folder / f"scene_{number:02d}.png")
        last_picture = ["-sseof", "-0.1", "-i", str(clip), "-update", "1", "-frames:v", "1"]
        subprocess.run([*FFMPEG, *last_picture, still], check=True)
    stills = [np.asarray(Pillow.open(f).convert("RGB"))[::2, ::2] for f in sorted(folder.glob("scene_*.png"))]
    stills += [np.full_like(stills[0], (14, 17, 15))] * (len(stills) % 2)  # paper
    pairs = [np.hstack(stills[n : n + 2]) for n in range(0, len(stills), 2)]
    Pillow.fromarray(np.vstack(pairs)).save(folder / "drift_video_graphics.png")
    print(write_script(), "words")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as scratch:
        main(scratch, *sys.argv[1:])
