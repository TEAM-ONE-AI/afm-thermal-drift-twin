"""Read the drift out of AFM images: against a reference image, or from two scan directions."""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates


@dataclass
class Reference:
    """An image taken in thermal equilibrium: nothing drifts, so every pixel is where it says it is."""

    axis_nm: np.ndarray
    height_nm: np.ndarray  # [y, x]

    def __post_init__(self):
        smooth = gaussian_filter(self.height_nm, 1.0)
        slope_y, slope_x = np.gradient(smooth, self.axis_nm, self.axis_nm)
        look_up = lambda v: RegularGridInterpolator((self.axis_nm,) * 2, v, bounds_error=False, fill_value=np.nan)
        self.height, self.slope_x, self.slope_y = look_up(smooth), look_up(slope_x), look_up(slope_y)


def raster(scan, direction="x"):
    """Commanded position and time of every pixel [line, pixel]. The lines run along x or along y."""
    n = scan["pixels"]
    axis = (np.arange(n) + 0.5) * scan["size_nm"] / n
    along, across = np.meshgrid(axis, axis)
    line_time = 1 / scan["line_rate_Hz"]
    time = np.arange(n)[:, None] * line_time + (np.arange(n) + 0.5) / n * line_time / 2
    return (along, across, time) if direction == "x" else (across, along, time)


def record(surface, x, y, time_s, drift, rng, noise_nm):
    """What the microscope records. drift(time) gives [..., xyz] in nm."""
    d = drift(time_s)
    return surface(x - d[..., 0], y - d[..., 1]) + d[..., 2] + rng.normal(0, noise_nm, x.shape)


def match_strip(reference, x, y, time, height, start, middle_s):
    """Drift during a few scan lines: position and speed at their middle, so that they fit the reference.

    x, y, time, height: [line, pixel] of the strip. Each line gets its own height offset, because an AFM line can sit a
    little higher or lower than the next (feedback, line levelling); the z drift and its speed are the mean and the
    trend of those offsets. Returns the six numbers (x, y, z in nm and their speeds in nm/s), their uncertainty, and
    the share of usable pixels.
    """
    lines, pixels = np.shape(height)
    since, p = (time - middle_s).ravel(), np.array(start, float)
    line_of = np.repeat(np.arange(lines), pixels)
    line_since = np.asarray(time - middle_s, float).mean(1)  # time of each line relative to the middle
    offsets = p[2] + p[5] * line_since
    x, y, height = x.ravel(), y.ravel(), height.ravel()
    each_line = (line_of[:, None] == np.arange(lines)[None]).astype(float)
    for _ in range(12):
        place = np.stack([y - p[1] - p[4] * since, x - p[0] - p[3] * since], -1)
        expected = reference.height(place)
        good = np.isfinite(expected)
        if good.mean() < 0.5:
            return p, np.full(6, np.inf), good.mean()
        slope = np.stack([-reference.slope_x(place), -reference.slope_y(place)], -1)
        design = np.hstack([slope, slope * since[:, None], each_line])[good]  # x, y, their speeds, one offset per line
        gap = (height - expected - offsets[line_of])[good]
        weight = 1 / np.maximum(1, np.abs(gap) / (2 * np.median(np.abs(gap)) + 1e-9))  # a few odd pixels may not decide
        normal = (design * weight[:, None]).T @ design
        ridge = 1e-9 * np.diag(np.diag(normal)) + 1e-9 * np.eye(len(normal))  # a line outside the reference stays put
        step = np.linalg.solve(normal + ridge, (design * weight[:, None]).T @ gap)
        p[[0, 1, 3, 4]] += step[:4]
        offsets = offsets + step[4:]
        trend = np.polyfit(line_since, offsets, 1)
        p[2], p[5] = trend[1], trend[0]
        if np.abs(step[:2]).max() < 0.01 and np.abs(step[4:]).max() < 0.01:
            break
    cov = np.linalg.pinv(normal) * np.average(gap**2, weights=weight)
    to_trend = np.linalg.pinv(np.vstack([np.ones(lines), line_since]).T)  # offsets -> (z, z speed)
    z_cov = to_trend @ cov[4:, 4:] @ to_trend.T
    spread = np.sqrt(np.r_[np.diag(cov)[:2], z_cov[0, 0], np.diag(cov)[2:4], z_cov[1, 1]])
    return p, spread, good.mean()


def drift_from_images(reference, scans, lines_per_strip=16):
    """Follow the drift through back-to-back scans that start in equilibrium.

    scans: list of (x, y, time, height). Returns times, drift [strip, xyz] and its uncertainty.
    Each strip starts from where the previous one was heading, so the drift may become much larger than a feature.
    """
    now, last_s, rows = np.zeros(6), 0.0, []
    for x, y, time, height in scans:
        for first in range(0, len(x), lines_per_strip):
            cut = np.s_[first : first + lines_per_strip]
            middle = float(np.round(time[cut].mean()))
            guess = now.copy()
            guess[:3] += guess[3:] * (middle - last_s)
            found, spread, _ = match_strip(reference, x[cut], y[cut], time[cut], height[cut], guess, middle)
            if np.isfinite(spread).all() and spread[:2].max() < 20:
                rows.append((middle, *found[:3], *spread[:3]))
                now, last_s = found, middle
    total = sum(-(-len(x) // lines_per_strip) for x, *_ in scans)
    if not rows:
        raise ValueError(f"none of the {total} strips could be matched to the reference")
    if len(rows) < total:
        warnings.warn(f"{total - len(rows)} of {total} strips could not be matched and were skipped", stacklevel=2)
    rows = np.array(rows)
    return rows[:, 0], rows[:, 1:4], rows[:, 4:]


# ---------------------------------------------------------------- two scan directions, no reference needed
def put_back(scan, height, time_s, drift, direction, margin_nm):
    """Move every pixel to where the tip really was. Returns the height and the recording time on a larger canvas."""
    if direction == "y":  # the same problem with x and y swapped
        swapped = lambda t: drift(t)[..., [1, 0, 2]]
        return [v.T for v in put_back(scan, height, time_s, swapped, "x", margin_nm)]
    nm, n = scan["size_nm"] / scan["pixels"], scan["pixels"]
    extra = round(margin_nm / nm)
    place = np.arange(-extra, n + extra, dtype=float)
    pixel_x, line_y = np.meshgrid(place, place)
    column, line = pixel_x, line_y
    when = lambda row, col: time_s[0, 0] + row / scan["line_rate_Hz"] + col / n / scan["line_rate_Hz"] / 2
    for _ in range(12):
        d = drift(when(np.clip(line, 0, n - 1), np.clip(column, 0, n - 1)))
        column, line = pixel_x + d[..., 0] / nm, line_y + d[..., 1] / nm
    seen = map_coordinates(height, [line, column], order=1, mode="constant", cval=np.nan)
    time_map = when(np.clip(line, 0, n - 1), np.clip(column, 0, n - 1))
    return [seen - drift(time_map)[..., 2], time_map]


class Corrected:
    """A drift forecast plus a smooth correction: one polynomial in time for each of x, y and z."""

    def __init__(self, forecast, start_s, length_s, weights):
        self.forecast, self.start_s, self.length_s = forecast, start_s, length_s
        self.weights = weights

    def basis(self, time_s):
        return np.polynomial.legendre.legvander(2 * (time_s - self.start_s) / self.length_s - 1, len(self.weights) - 1)

    def __call__(self, time_s):
        return self.forecast(time_s) + self.basis(time_s) @ self.weights


def agree(scan, scans, forecasts, margin_nm=500.0, blurs=(8, 4, 2, 1), order=3):
    """Correct the drift of two scans of the same area, one along x and one along y, until they show the same surface.

    scans: [(height, time, direction), ...]. A line takes half a second, so each image is nearly right along its own
    lines; the other image is nearly right in the other direction. A step is kept only if the two images agree better
    after it. Returns the two corrected drifts and how well the images agree (nm) before and after.
    """
    length = scan["pixels"] / scan["line_rate_Hz"]
    nothing, size = np.zeros((order + 1, 3)), 3 * (order + 1)
    drifts = [Corrected(f, time[0, 0], length, nothing) for f, (_, time, _) in zip(forecasts, scans)]
    nm = scan["size_nm"] / scan["pixels"]

    def compare(drifts, heights):
        """The height difference between the two images, and how it reacts to 1 nm of each correction."""
        design, pictures = [], []
        for sign, drift, height, (_, time, direction) in zip((1, -1), drifts, heights, scans):
            picture, when = put_back(scan, height, time, drift, direction, margin_nm)
            slope_y, slope_x = np.gradient(picture, nm)
            move = np.stack([slope_x, slope_y, -np.ones_like(picture)], -1)
            design.append(sign * (drift.basis(when)[..., :, None] * move[..., None, :]).reshape(*when.shape, size))
            pictures.append(picture)
        A, gap = np.concatenate(design, -1)[::3, ::3], (pictures[1] - pictures[0])[::3, ::3]
        good = np.isfinite(A).all(-1) & np.isfinite(gap)
        overlap = good.sum() * 9 / scan["pixels"] ** 2
        return A[good], gap[good], float(np.mean(np.minimum(np.abs(gap[good]), 50))) if overlap > 0.4 else np.inf

    history = []
    for blur in blurs:
        heights = [gaussian_filter(height, blur) for height, _, _ in scans]
        A, gap, misfit = compare(drifts, heights)
        history.append(misfit)
        for _ in range(10):
            if not np.isfinite(misfit):
                break
            weight = 1 / np.maximum(1, np.abs(gap) / (2 * np.median(np.abs(gap)) + 1e-9))
            normal = (A * weight[:, None]).T @ A
            step = np.linalg.solve(normal + 1e-6 * len(A) * np.eye(2 * size), (A * weight[:, None]).T @ gap)
            step *= min(1, 100 / np.abs(step).max())
            for shorten in (1, 0.5, 0.25, 0.1):
                changes = [shorten * part.reshape(-1, 3) for part in (step[:size], step[size:])]
                trial = [
                    Corrected(d.forecast, d.start_s, d.length_s, d.weights + change)
                    for d, change in zip(drifts, changes)
                ]
                result = compare(trial, heights)
                if result[2] < misfit:
                    break
            else:
                break
            drifts, (A, gap, misfit) = trial, result
            if np.abs(step).max() * shorten < 0.02:
                break
    return drifts, (
        compare([Corrected(f, d.start_s, length, nothing) for f, d in zip(forecasts, drifts)], heights)[2],
        misfit,
    )


def merge(scan, scans, drifts, margin_nm=500.0):
    """One image from several scans: the mean where they overlap, whichever exists elsewhere."""
    layers = [
        put_back(scan, height, time, drift, direction, margin_nm)[0]
        for drift, (height, time, direction) in zip(drifts, scans)
    ]
    count = np.isfinite(layers).sum(0)
    return np.where(count > 0, np.nansum(layers, 0) / np.maximum(count, 1), np.nan)
