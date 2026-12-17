"""Checks against answers known in advance. Run with: uv run pytest"""

import tomllib
from pathlib import Path

import numpy as np
import pytest

from thermal_drift_twin import images
from thermal_drift_twin import scan as sc
from thermal_drift_twin.instrument import textbook_twin
from thermal_drift_twin.thermal import HeatingProgramme, ThermalNetwork, simulate_temperatures

CONFIG = tomllib.loads((Path(__file__).parents[1] / "config" / "config.toml").read_text())


def test_no_heating_means_no_drift():
    result = textbook_twin(CONFIG).run(HeatingProgramme(0, 4, 10, 4, 10))
    assert np.all(result["displacement_nm"] == 0)


def test_one_body_matches_the_textbook_exponential():
    net = ThermalNetwork({"stage": 10.0}, {"stage-ambient": 0.1})
    full_power = dict(proportional_W_per_K=1e9, integral_W_per_K_s=0, max_power_W=2.0)
    T, _ = simulate_temperatures(net, np.full(301, 1e3), full_power, 1.0)
    t = np.arange(301)
    assert T[:, 0] == pytest.approx(20 * (1 - np.exp(-t / 100)), abs=1e-9)


def test_heat_is_conserved():
    twin = textbook_twin(CONFIG)
    result = twin.run(HeatingProgramme(**CONFIG["programmes"]["setup"]))
    T, dt, net = result["temperatures"], 1.0, twin.network
    stored = T[-1] @ [net.heat_capacity[b] for b in net.bodies]
    middle = (T[1:] + T[:-1]) / 2
    lost = sum(
        g * middle[:, net.bodies.index(k.split("-")[0])].sum() * dt
        for k, g in net.conductance.items()
        if k.endswith("ambient")
    )
    assert stored + lost == pytest.approx(result["power"].sum() * dt, rel=1e-3)


def test_smaller_time_step_gives_the_same_drift():
    twin, programme = textbook_twin(CONFIG), HeatingProgramme(**CONFIG["programmes"]["held_out"])
    end = programme.corner_times_s()[-1]
    runs = {}
    for dt in (1.0, 0.25):
        t = np.arange(0, end + dt / 2, dt)
        runs[dt] = twin.run_setpoint(t, programme.setpoint(t))["displacement_nm"]
    fine = runs[0.25][::4]
    assert np.abs(runs[1.0] - fine).max() < 0.01 * np.abs(fine).max()


def test_drift_moves_a_dot_by_the_displacement_at_the_moment_it_is_scanned(monkeypatch):
    """Constant velocity: each dot must appear shifted by velocity x (time its line was scanned)."""
    monkeypatch.setattr(sc, "HILLS", [])  # dots only: a hill's flank would bias the centroid
    scan = CONFIG["scan"]
    x, y, time = sc.raster(scan)
    velocity = np.array([0.20, 0.10, 0.0])  # nm/s
    picture = sc.image(x, y, time[..., None] * velocity)
    reference = sc.image(x, y, np.zeros(x.shape + (3,)))
    half = sc.DOT_SPACING_NM / 2
    for cx, cy in ((1750, 250), (250, 750), (1750, 1750)):
        box = (abs(x - cx) < half) & (abs(y - cy) < half)
        centre = lambda h: np.array([np.sum(h[box] ** 4 * v[box]) / np.sum(h[box] ** 4) for v in (x, y)])
        expected = velocity[:2] * np.mean(time[box])
        assert centre(picture) - centre(reference) == pytest.approx(expected, abs=1.0)


def test_perfect_prediction_removes_the_distortion():
    scan = CONFIG["scan"] | {"height_noise_nm": 0.0}
    x, y, time = sc.raster(scan)
    moved = np.stack([0.3 * time, -0.2 * time, 1.5 * time], -1)
    fixed = sc.compensated_scan(scan, moved, moved, np.random.default_rng(0))
    assert fixed == pytest.approx(sc.surface_height(x, y), abs=1e-9)


def test_the_fast_simulator_matches_the_twin():
    from scripts.compare_models import base_model

    result = textbook_twin(CONFIG).run(HeatingProgramme(**CONFIG["programmes"]["held_out"]))
    assert base_model().predict(result["t"], result["setpoint"]) == pytest.approx(result["displacement_nm"], abs=1e-6)


def test_repairing_an_image_with_the_true_drift_restores_the_surface():
    scan = CONFIG["scan"]
    x, y, time = sc.raster(scan)
    moved = np.stack([300 * (time / 256) ** 1.4, -120 * time / 256, 900 * time / 256], -1)
    wide_x, wide_y, repaired = sc.undistort(scan, sc.image(x, y, moved), moved)
    measured = np.isfinite(repaired)
    assert 0.9 < measured.sum() / x.size < 1.1
    assert np.abs(repaired - sc.surface_height(wide_x, wide_y))[measured].max() < 1.0


def bumps(x, y):
    return sc.surface_height(x, y) + 30 * np.exp(-((x - 900) ** 2 + (y - 1700) ** 2) / 2e4)


def curved_drift(time):
    share = np.asarray(time) / 512
    return np.stack([120 * share**1.5, -60 * share, 400 * share], -1)


def test_strips_of_an_image_give_the_drift():
    axis, rng = np.arange(-400.0, 2401.0, 7.0), np.random.default_rng(0)
    reference = images.Reference(axis, bumps(*np.meshgrid(axis, axis)))
    x, y, time = images.raster(CONFIG["scan"])
    scans = [(x, y, t, images.record(bumps, x, y, t, curved_drift, rng, 0.2)) for t in (time, time + 256)]
    when, drift, _ = images.drift_from_images(reference, scans)
    assert len(when) == 32
    assert np.abs(drift - curved_drift(when)).max() < 1.5


def test_two_scan_directions_correct_a_wrong_forecast():
    rng, scans, times = np.random.default_rng(0), [], []
    for n, direction in enumerate("xy"):
        x, y, time = images.raster(CONFIG["scan"], direction)
        times.append(time + 256 * n)
        scans.append((images.record(bumps, x, y, times[-1], curved_drift, rng, 0.2), times[-1], direction))
    wrong = lambda time: 0.9 * curved_drift(time)
    drifts, (before, after) = images.agree(CONFIG["scan"], scans, [wrong, wrong])
    gap = np.concatenate([(d(t) - curved_drift(t)).reshape(-1, 3) for d, t in zip(drifts, times)])
    assert after < 0.3 < before
    assert (gap - gap.mean(0)).std(0).max() < 1.0


def test_drift_per_kelvin_is_expansion_times_length():
    for body, values in CONFIG["twin"]["drift_nm_per_K"].items():
        part = CONFIG["twin"]["expansion"][body]
        assert part["per_MK"] * np.array(part["length_mm"]) == pytest.approx(values, rel=0.05)


def test_flexible_network_with_no_extras_is_the_plain_twin():
    from dataclasses import replace

    from scripts.compare_models import base_model, setpoint_of

    plain = base_model()
    t, setpoint = setpoint_of([(40, 4, 30, 4, 20)])
    flexible = replace(plain, flexible=True)
    assert flexible.extra_count() == 2 * 9 + 12  # a hidden body on each link, a weak link for each unlinked pair
    gap = np.abs(flexible.run(t, setpoint) - plain.run(t, setpoint)).max()
    assert gap < 1e-3 * np.abs(plain.run(t, setpoint)).max()
