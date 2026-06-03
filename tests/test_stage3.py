"""Tests for stage 3: trajectory canonicalization."""

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# anchor_from_bbox
# ---------------------------------------------------------------------------

def test_anchor_from_bbox(stage3):
    # bbox (100, 200, 300, 500): bottom-center is (200, 500)
    assert stage3.anchor_from_bbox(100, 200, 300, 500) == (200.0, 500.0)


# ---------------------------------------------------------------------------
# interpolate_gaps
# ---------------------------------------------------------------------------

def test_interpolate_gaps_empty(stage3):
    f, x, y, inf = stage3.interpolate_gaps([], np.array([]), np.array([]), 8)
    assert len(f) == 0 and len(x) == 0 and len(y) == 0 and len(inf) == 0


def test_interpolate_gaps_no_gaps(stage3):
    """Three consecutive frames: nothing to interpolate."""
    frames = [10, 11, 12]
    xs = np.array([100.0, 110.0, 120.0])
    ys = np.array([200.0, 210.0, 220.0])
    f, x, y, inf = stage3.interpolate_gaps(frames, xs, ys, max_gap_frames=8)

    np.testing.assert_array_equal(f, [10, 11, 12])
    np.testing.assert_allclose(x, xs)
    np.testing.assert_allclose(y, ys)
    assert not inf.any()


def test_interpolate_gaps_fills_short_gap(stage3):
    """One missing frame between observations: linearly interpolated, flagged inferred."""
    frames = [10, 12]  # frame 11 missing
    xs = np.array([100.0, 200.0])
    ys = np.array([50.0, 150.0])
    f, x, y, inf = stage3.interpolate_gaps(frames, xs, ys, max_gap_frames=8)

    np.testing.assert_array_equal(f, [10, 11, 12])
    np.testing.assert_allclose(x, [100.0, 150.0, 200.0])
    np.testing.assert_allclose(y, [50.0, 100.0, 150.0])
    np.testing.assert_array_equal(inf, [False, True, False])


def test_interpolate_gaps_drops_long_gap(stage3):
    """Gap exceeding max_gap_frames: frames dropped, only observations kept."""
    frames = [10, 20]  # 9-frame gap
    xs = np.array([100.0, 200.0])
    ys = np.array([50.0, 150.0])
    f, x, y, inf = stage3.interpolate_gaps(frames, xs, ys, max_gap_frames=5)

    np.testing.assert_array_equal(f, [10, 20])
    np.testing.assert_allclose(x, [100.0, 200.0])
    np.testing.assert_allclose(y, [50.0, 150.0])
    assert not inf.any()


def test_interpolate_gaps_mixed(stage3):
    """Short gap filled, long gap dropped, in the same track."""
    frames = [10, 11, 13, 20]  # 1-frame gap (fill), then 6-frame gap (drop)
    xs = np.array([10.0, 20.0, 40.0, 100.0])
    ys = np.array([0.0, 0.0, 0.0, 0.0])
    f, x, y, inf = stage3.interpolate_gaps(frames, xs, ys, max_gap_frames=3)

    # frame 12 should be filled; 14-19 should be dropped
    np.testing.assert_array_equal(f, [10, 11, 12, 13, 20])
    np.testing.assert_allclose(x, [10.0, 20.0, 30.0, 40.0, 100.0])
    np.testing.assert_array_equal(inf, [False, False, True, False, False])


# ---------------------------------------------------------------------------
# smooth_savgol
# ---------------------------------------------------------------------------

def test_smooth_savgol_passthrough_when_short(stage3):
    """Track shorter than window: returned unchanged."""
    xs = np.array([1.0, 2.0, 3.0])
    ys = np.array([4.0, 5.0, 6.0])
    sx, sy = stage3.smooth_savgol(xs, ys, window=5, order=2)
    np.testing.assert_array_equal(sx, xs)
    np.testing.assert_array_equal(sy, ys)


def test_smooth_savgol_reduces_noise(stage3):
    """Noisy linear sequence: smoothed output has lower deviation from the underlying line."""
    n = 21
    t = np.arange(n, dtype=float)
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1.0, n)
    xs = t + noise
    ys = 2.0 * t + noise

    sx, sy = stage3.smooth_savgol(xs, ys, window=5, order=2)
    # smoothed should be closer to the underlying line (t, 2t) than raw
    assert np.std(sx - t) < np.std(xs - t)
    assert np.std(sy - 2 * t) < np.std(ys - 2 * t)


# ---------------------------------------------------------------------------
# project_ground
# ---------------------------------------------------------------------------

def test_project_ground_identity(stage3):
    H = np.eye(3)
    xs = np.array([1.0, 2.0, 3.0])
    ys = np.array([10.0, 20.0, 30.0])
    xg, yg = stage3.project_ground(H, xs, ys)
    np.testing.assert_allclose(xg, xs)
    np.testing.assert_allclose(yg, ys)


def test_project_ground_round_trip_via_stage1(stage1, stage3):
    """End-to-end: pick pixels, apply a known H to get world coords, fit H via
    stage 1's solver, then verify stage 3's projector reproduces the world."""
    H_true = np.array([
        [0.02, 0.001, -0.10],
        [0.0005, 0.018, 0.20],
        [1e-5, 5e-5, 1.0],
    ])
    pixel = np.array([(10.0, 10), (200, 15), (15, 180), (210, 190), (100, 100)])
    src_h = np.hstack([pixel, np.ones((len(pixel), 1))])
    proj = (H_true @ src_h.T).T
    world = proj[:, :2] / proj[:, 2:3]

    H_fit, _ = stage1.compute_homography(pixel.tolist(), world.tolist())
    xg, yg = stage3.project_ground(H_fit, pixel[:, 0], pixel[:, 1])

    np.testing.assert_allclose(xg, world[:, 0], atol=1e-6)
    np.testing.assert_allclose(yg, world[:, 1], atol=1e-6)


# ---------------------------------------------------------------------------
# points_in_polygon
# ---------------------------------------------------------------------------

def test_points_in_polygon_square(stage3):
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
    xs = np.array([5.0, -1.0, 5.0, 9.9])
    ys = np.array([5.0, 5.0, 20.0, 9.9])
    inside = stage3.points_in_polygon(xs, ys, sq)
    assert list(inside) == [True, False, False, True]


# ---------------------------------------------------------------------------
# is_static_in_region  (stall false-positive filter)
# ---------------------------------------------------------------------------

import polars as pl

_STALL = [np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=float)]


def _track(xs1, xs2, ys2, cls="car"):
    n = len(xs1)
    return pl.DataFrame({
        "x1": xs1, "x2": xs2, "y2": ys2,
        "class": [cls] * n, "id": [1] * n, "frame": list(range(n)),
    })


def test_static_inside_stall_is_dropped(stage3):
    """Anchor parked at ~(50,50) with tiny jitter, inside the stall -> True."""
    t = _track([40, 41, 40], [60, 61, 60], [50, 51, 50])
    assert stage3.is_static_in_region(t, _STALL, move_thresh_px=20, inside_frac=0.6)


def test_moving_track_is_kept(stage3):
    """Anchor sweeps across the frame -> large span -> not static -> False."""
    t = _track([0, 100, 290], [40, 140, 330], [50, 55, 60])
    assert not stage3.is_static_in_region(t, _STALL, move_thresh_px=20, inside_frac=0.6)


def test_static_outside_stall_is_kept(stage3):
    """A real parked car outside the stall polygon is spared."""
    t = _track([400, 401, 400], [440, 441, 440], [300, 301, 300])
    assert not stage3.is_static_in_region(t, _STALL, move_thresh_px=20, inside_frac=0.6)


def test_no_polygons_keeps_everything(stage3):
    t = _track([40, 41, 40], [60, 61, 60], [50, 51, 50])
    assert not stage3.is_static_in_region(t, [], move_thresh_px=20, inside_frac=0.6)


def test_load_region_polygons_filters_by_label(stage3, tmp_path, monkeypatch):
    import json
    scene = tmp_path / "data" / "scene" / "demo"
    scene.mkdir(parents=True)
    (scene / "polygons.json").write_text(json.dumps({"polygons": [
        {"label": "market_stall", "vertices": [[0, 0], [10, 0], [10, 10]]},
        {"label": "aisle", "vertices": [[0, 0], [5, 0], [5, 5]]},
    ]}))
    monkeypatch.chdir(tmp_path)
    polys = stage3.load_region_polygons("demo", ["market_stall"])
    assert len(polys) == 1 and polys[0].shape == (3, 2)
