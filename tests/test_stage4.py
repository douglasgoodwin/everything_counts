"""Tests for stage 4: feature extraction."""

import math

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# kinematics
# ---------------------------------------------------------------------------

def test_kinematics_straight_line(stage4):
    """Moving in +x at 1 m/s for 5 samples at 1 Hz."""
    times = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    xs = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    ys = np.zeros(5)
    speed, heading, dh = stage4.kinematics(times, xs, ys)

    np.testing.assert_allclose(speed, [1.0, 1.0, 1.0, 1.0, 1.0])
    # heading is 0 rad (+x) throughout
    np.testing.assert_allclose(heading[1:], 0.0, atol=1e-9)
    # heading_change is 0 between consecutive +x moves
    np.testing.assert_allclose(dh[1:], 0.0, atol=1e-9)


def test_kinematics_right_angle_turn(stage4):
    """+x for 2 samples, then +y for 2 samples: heading_change = +π/2."""
    times = np.array([0.0, 1.0, 2.0, 3.0])
    xs = np.array([0.0, 1.0, 1.0, 1.0])
    ys = np.array([0.0, 0.0, 1.0, 2.0])
    speed, heading, dh = stage4.kinematics(times, xs, ys)

    # speed magnitudes: 1, 1, 1, 1 (unit step each second)
    np.testing.assert_allclose(speed, [1.0, 1.0, 1.0, 1.0])
    # heading at index 2 (first +y move) should be +π/2; the change is +π/2 vs prior 0
    assert math.isclose(heading[2], math.pi / 2, abs_tol=1e-9)
    assert math.isclose(dh[2], math.pi / 2, abs_tol=1e-9)


def test_kinematics_stationary(stage4):
    """No motion at all: speed zero, heading NaN, change zero."""
    times = np.array([0.0, 1.0, 2.0])
    xs = np.zeros(3)
    ys = np.zeros(3)
    speed, heading, dh = stage4.kinematics(times, xs, ys)

    np.testing.assert_allclose(speed, [0.0, 0.0, 0.0])
    assert np.isnan(heading).all()


def test_kinematics_empty(stage4):
    speed, heading, dh = stage4.kinematics(np.array([]), np.array([]), np.array([]))
    assert len(speed) == 0 and len(heading) == 0 and len(dh) == 0


# ---------------------------------------------------------------------------
# dwell_radius
# ---------------------------------------------------------------------------

def test_dwell_radius_stationary(stage4):
    """All samples at the same point: dwell radius is zero everywhere."""
    times = np.linspace(0, 10, 11)
    xs = np.full(11, 5.0)
    ys = np.full(11, 7.0)
    r = stage4.dwell_radius(times, xs, ys, window_s=4.0)
    np.testing.assert_allclose(r, 0.0)


def test_dwell_radius_outside_window(stage4):
    """Two samples 10s apart with a 4s window: each sees only itself."""
    times = np.array([0.0, 10.0])
    xs = np.array([0.0, 100.0])
    ys = np.array([0.0, 0.0])
    r = stage4.dwell_radius(times, xs, ys, window_s=4.0)
    np.testing.assert_allclose(r, [0.0, 0.0])


def test_dwell_radius_captures_motion(stage4):
    """Sample at the origin, then at (3, 4), 1s apart, window 4s:
    each should see the other; max distance is 5."""
    times = np.array([0.0, 1.0])
    xs = np.array([0.0, 3.0])
    ys = np.array([0.0, 4.0])
    r = stage4.dwell_radius(times, xs, ys, window_s=4.0)
    np.testing.assert_allclose(r, [5.0, 5.0])


# ---------------------------------------------------------------------------
# neighbors_at_frame
# ---------------------------------------------------------------------------

def test_neighbors_single_track(stage4):
    rows = [{"id": 1, "x_ground": 0.0, "y_ground": 0.0}]
    stage4.neighbors_at_frame(rows, radius_m=2.0)
    assert rows[0]["nearest_neighbor_id"] is None
    assert rows[0]["nearest_neighbor_dist"] is None
    assert rows[0]["n_neighbors_within_radius"] == 0


def test_neighbors_two_tracks(stage4):
    rows = [
        {"id": 1, "x_ground": 0.0, "y_ground": 0.0},
        {"id": 2, "x_ground": 3.0, "y_ground": 4.0},
    ]
    stage4.neighbors_at_frame(rows, radius_m=10.0)
    assert rows[0]["nearest_neighbor_id"] == 2
    assert rows[0]["nearest_neighbor_dist"] == pytest.approx(5.0)
    assert rows[0]["n_neighbors_within_radius"] == 1
    assert rows[1]["nearest_neighbor_id"] == 1
    assert rows[1]["nearest_neighbor_dist"] == pytest.approx(5.0)


def test_neighbors_radius_excludes_far(stage4):
    """Radius below the pair distance: each track sees its neighbor but counts 0."""
    rows = [
        {"id": 1, "x_ground": 0.0, "y_ground": 0.0},
        {"id": 2, "x_ground": 10.0, "y_ground": 0.0},
    ]
    stage4.neighbors_at_frame(rows, radius_m=2.0)
    assert rows[0]["nearest_neighbor_id"] == 2
    assert rows[0]["nearest_neighbor_dist"] == pytest.approx(10.0)
    assert rows[0]["n_neighbors_within_radius"] == 0


def test_neighbors_cluster(stage4):
    """Five close-by tracks: each sees four neighbors within a generous radius."""
    rows = [{"id": i, "x_ground": float(i), "y_ground": 0.0} for i in range(5)]
    stage4.neighbors_at_frame(rows, radius_m=10.0)
    for r in rows:
        assert r["n_neighbors_within_radius"] == 4


# ---------------------------------------------------------------------------
# compute_features end-to-end (small synthetic trajectory table)
# ---------------------------------------------------------------------------

def test_compute_features_rejects_null_ground(stage4):
    """If x_ground/y_ground are all null, raise a clear error."""
    import polars as pl
    traj = pl.DataFrame({
        "frame": [0, 1], "time": [0.0, 0.25], "id": [0, 0],
        "class": ["person", "person"],
        "x_img": [10.0, 20.0], "y_img": [10.0, 10.0],
        "x_ground": [None, None], "y_ground": [None, None],
        "visible": [True, True], "inferred": [False, False],
    }, schema_overrides={"x_ground": pl.Float64, "y_ground": pl.Float64})

    with pytest.raises(ValueError, match="x_ground"):
        stage4.compute_features(
            traj, dwell_windows_s=[2.0], stationary_speed_mps=0.3, neighbor_radius_m=2.0)


# ---------------------------------------------------------------------------
# zone assignment (polygon context)
# ---------------------------------------------------------------------------

def test_point_in_poly_basic(stage4):
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
    assert stage4.point_in_poly(5, 5, sq)
    assert not stage4.point_in_poly(-1, 5, sq)


def test_assign_zone_circulation_beats_structure(stage4):
    """A point inside both aisle and market_stall is labeled aisle (walks > structure)."""
    big = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
    lane = np.array([[4, 0], [6, 0], [6, 10], [4, 10]], dtype=float)
    polys = [{"label": "market_stall", "verts": big}, {"label": "aisle", "verts": lane}]
    assert stage4.assign_zone(5, 5, polys) == "aisle"      # in both -> aisle wins
    assert stage4.assign_zone(1, 5, polys) == "market_stall"  # stall only
    assert stage4.assign_zone(50, 50, polys) is None       # outside all


def test_dist_point_to_polygon(stage4):
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
    # point 5 units left of the left edge
    assert abs(stage4.dist_point_to_polygon(-5, 5, sq) - 5.0) < 1e-6
