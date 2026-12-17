"""Imaging: a known surface, a timed raster, and what drift does to the picture."""

import numpy as np
from scipy.ndimage import map_coordinates

DOT_SPACING_NM, DOT_WIDTH_NM, DOT_HEIGHT_NM = 250.0, 35.0, 20.0
HILLS = [(600, 1350, 190, 60), (1400, 1450, 140, 45), (1150, 600, 230, 70)]  # x, y, width, height in nm


def surface_height(x, y):
    """The reference sample: a square grid of dots with three hills. Exact everywhere, so nothing is interpolated."""
    to_dot = lambda v: (v + DOT_SPACING_NM / 2) % DOT_SPACING_NM - DOT_SPACING_NM / 2
    h = DOT_HEIGHT_NM * np.exp(-(to_dot(x) ** 2 + to_dot(y) ** 2) / (2 * DOT_WIDTH_NM**2))
    for x0, y0, width, height in HILLS:
        h = h + height * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * width**2))
    return h


def raster(scan):
    """Commanded position and time of every pixel; rows are scan lines, slow axis is y."""
    n = scan["pixels"]
    axis = (np.arange(n) + 0.5) * scan["size_nm"] / n
    x, y = np.meshgrid(axis, axis)
    line_time = 1 / scan["line_rate_Hz"]
    time = np.arange(n)[:, None] * line_time + (np.arange(n) + 0.5) / n * line_time / 2
    return x, y, time


def displacement_during_scan(t, displacement_nm, start_s, pixel_time):
    """Sample displacement [row, column, xyz] since the scan began."""
    at = lambda when: np.stack([np.interp(when, t, d) for d in displacement_nm.T], -1)
    return at(start_s + pixel_time) - at(np.array(start_s))


def image(x, y, moved, rng=None, noise_nm=0.0):
    """The surface moved by d, so the tip at x touches the point that was at x - d, raised by dz."""
    h = surface_height(x - moved[..., 0], y - moved[..., 1]) + moved[..., 2]
    return h if rng is None else h + rng.normal(0, noise_nm, h.shape)


def level_lines(h):
    """The usual operator step: subtract each line's median."""
    return h - np.median(h, axis=1, keepdims=True)


def remove_slope(h):
    """Take out the smooth slope that height drift leaves, for display. h is [line, pixel].

    Setting every line to the same median would also erase features that run along the lines, so only a quadratic curve
    through the line medians is subtracted.
    """
    line = np.linspace(-1, 1, len(h))
    trend = np.polynomial.polynomial.polyfit(line, np.median(h, axis=1), 2)
    return h - np.polynomial.polynomial.polyval(line, trend)[:, None]


def compensated_scan(scan, true_moved, predicted_moved, rng):
    """Steer the tip by the predicted displacement and subtract the predicted height."""
    x, y, _ = raster(scan)
    h = image(x + predicted_moved[..., 0], y + predicted_moved[..., 1], true_moved, rng, scan["height_noise_nm"])
    return h - predicted_moved[..., 2]


def undistort(scan, recorded, predicted_moved, margin_nm=400.0):
    """Repair an image that is already taken: put every pixel back where the tip really was on the surface.

    A pixel aimed at x touched the surface at x - d. The repaired image is therefore a slanted patch on a canvas
    that is `margin_nm` larger on every side; places that were never measured are NaN.
    Returns the canvas positions x, y and the repaired heights.
    """
    pixel_nm = scan["size_nm"] / scan["pixels"]
    extra = round(margin_nm / pixel_nm)
    axis = (np.arange(-extra, scan["pixels"] + extra) + 0.5) * pixel_nm
    x, y = np.meshgrid(axis, axis)
    sample = lambda values, row, column, outside: map_coordinates(
        values, [row, column], order=1, mode="nearest" if outside is None else "constant", cval=outside or 0.0
    )
    row, column = y / pixel_nm - 0.5, x / pixel_nm - 0.5
    aimed_row, aimed_column = row, column
    for _ in range(30):  # find the pixel whose own drift brought the tip to this place
        aimed_row, aimed_column = (
            row + sample(predicted_moved[..., 1], aimed_row, aimed_column, None) / pixel_nm,
            column + sample(predicted_moved[..., 0], aimed_row, aimed_column, None) / pixel_nm,
        )
    return x, y, sample(recorded - predicted_moved[..., 2], aimed_row, aimed_column, np.nan)
