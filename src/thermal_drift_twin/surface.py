"""A real AFM image as the surface of the simulated scans. Source and licence: data/afm/CREDIT.md.

The published picture shows height as colour. Its own colour bar turns the colours back into nanometres.
"""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d, map_coordinates, median_filter, rotate
from scipy.spatial import cKDTree

from .paths import DATA

PICTURE = DATA / "afm" / "copper_nanoparticles_afm.jpg"
PLOT = np.s_[8:741, 122:855]  # rows and columns of the image inside its axes
NM_PER_PIXEL = 4570 / 735  # the x axis: 4.57 um across the plot
BAR_COLUMN, BAR_ZERO_ROW, BAR_TOP_ROW = 994, 742, 489  # the bar runs from 0 to 65.6 nm, then stays white
WHITE_NM = 65.6
UPRIGHT_DEGREES = -18.0  # turns the stripes upright
CENTRE = (410, 400)  # row and column of the scan centre after turning


def _read():
    pixels = np.asarray(Image.open(PICTURE).convert("RGB")).astype(float)
    bar = pixels[BAR_TOP_ROW + 6 : BAR_ZERO_ROW - 1, BAR_COLUMN - 1 : BAR_COLUMN + 2].mean(1)[::-1]
    place = np.linspace(0, len(bar) - 1, 256)
    colours = np.stack([np.interp(place, np.arange(len(bar)), median_filter(c, 5)) for c in bar.T], 1)
    colours = np.maximum.accumulate(gaussian_filter1d(colours, 2, axis=0), axis=0)
    plot = pixels[PLOT]
    height = cKDTree(colours).query(plot)[1] / 255 * WHITE_NM
    smooth = median_filter(height, 7)
    cursor = plot[..., 1] > plot[..., 0] + 5  # the green cross of the viewer program
    speck = np.abs(height - median_filter(height, 3)) > 8
    height = np.where(cursor | speck, smooth, height)
    return colours, rotate(height, UPRIGHT_DEGREES, reshape=False, order=1, mode="nearest")


COLOURS, _HEIGHT = _read()


def surface_height(x, y):
    """Height in nm at x, y in nm, for a 2000 nm scan with its corner at (0, 0)."""
    column = CENTRE[1] + (np.asarray(x) - 1000) / NM_PER_PIXEL
    row = CENTRE[0] - (np.asarray(y) - 1000) / NM_PER_PIXEL
    return map_coordinates(_HEIGHT, [row, column], order=1, mode="nearest")


def colour(height_nm, low=0.0, high=WHITE_NM):
    """The colours of the original picture, as RGB bytes."""
    level = np.clip((height_nm - low) / (high - low), 0, 1) * 255
    return COLOURS[level.astype(int)].astype(np.uint8)
