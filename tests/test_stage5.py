"""Tests for stage 5: rule-based behavior labeling."""

import numpy as np
import polars as pl
import pytest


# ---------------------------------------------------------------------------
# find_runs
# ---------------------------------------------------------------------------

def test_find_runs_empty(stage5):
    assert stage5.find_runs(np.array([], dtype=bool)) == []


def test_find_runs_all_false(stage5):
    assert stage5.find_runs(np.array([False, False, False])) == []


def test_find_runs_all_true(stage5):
    assert stage5.find_runs(np.array([True, True, True])) == [(0, 2)]


def test_find_runs_mixed(stage5):
    # [T,T,F,T,T,T,F,T]
    cond = np.array([True, True, False, True, True, True, False, True])
    assert stage5.find_runs(cond) == [(0, 1), (3, 5), (7, 7)]


# ---------------------------------------------------------------------------
# find_runs_with_gaps
# ---------------------------------------------------------------------------

def test_find_runs_with_gaps_no_gap(stage5):
    cond = np.array([True, True, True])
    frames = [0, 1, 2]
    assert stage5.find_runs_with_gaps(cond, frames, max_gap_frames=4) == [(0, 2)]


def test_find_runs_with_gaps_splits_on_large_gap(stage5):
    cond = np.array([True, True, True, True])
    frames = [0, 1, 10, 11]  # gap of 9 frames between idx 1 and 2
    assert stage5.find_runs_with_gaps(cond, frames, max_gap_frames=4) == [(0, 1), (2, 3)]


def test_find_runs_with_gaps_keeps_run_when_gap_small(stage5):
    cond = np.array([True, True, True, True])
    frames = [0, 1, 4, 5]  # gap of 3 frames between idx 1 and 2 -- within max
    assert stage5.find_runs_with_gaps(cond, frames, max_gap_frames=4) == [(0, 3)]


# ---------------------------------------------------------------------------
# detect_linger
# ---------------------------------------------------------------------------

def _make_track(frames, times, ids, classes=None, x_ground=None, y_ground=None,
                speed_mps=None, dwell_5s=None, is_stationary=None,
                heading_change=None, dwell_2s=None, heading=None,
                x_img=None, y_img=None, nn_id=None, nn_dist=None, n_neighbors=None):
    n = len(frames)
    classes = classes or ["person"] * n
    x_img = x_img if x_img is not None else [0.0] * n
    y_img = y_img if y_img is not None else [0.0] * n
    x_ground = x_ground if x_ground is not None else [0.0] * n
    y_ground = y_ground if y_ground is not None else [0.0] * n
    speed_mps = speed_mps if speed_mps is not None else [0.0] * n
    heading = heading if heading is not None else [0.0] * n
    heading_change = heading_change if heading_change is not None else [0.0] * n
    is_stationary = is_stationary if is_stationary is not None else [True] * n
    dwell_2s = dwell_2s if dwell_2s is not None else [0.0] * n
    dwell_5s = dwell_5s if dwell_5s is not None else [0.0] * n
    nn_id = nn_id if nn_id is not None else [None] * n
    nn_dist = nn_dist if nn_dist is not None else [None] * n
    n_neighbors = n_neighbors if n_neighbors is not None else [0] * n
    return pl.DataFrame({
        "frame": frames, "time": times, "id": ids, "class": classes,
        "x_ground": x_ground, "y_ground": y_ground,
        "speed_mps": speed_mps,
        "heading_rad": heading, "heading_change_rad": heading_change,
        "is_stationary": is_stationary,
        "dwell_radius_2s": dwell_2s, "dwell_radius_5s": dwell_5s,
        "nearest_neighbor_id": nn_id, "nearest_neighbor_dist": nn_dist,
        "n_neighbors_within_radius": n_neighbors,
    }, schema_overrides={
        "nearest_neighbor_id": pl.Int64, "nearest_neighbor_dist": pl.Float64,
    })


def test_detect_linger_finds_long_dwell(stage5):
    # 10 frames at 1Hz, dwell radius 0.5m throughout
    track = _make_track(
        frames=list(range(10)), times=[float(i) for i in range(10)],
        ids=[7] * 10,
        dwell_5s=[0.5] * 10,
    )
    segs = stage5.detect_linger(track, max_dwell_radius_m=2.5, min_duration_s=4.0)
    assert len(segs) == 1
    assert segs[0]["behavior_label"] == "linger"
    assert segs[0]["primary_id"] == 7
    assert segs[0]["duration_sec"] == pytest.approx(9.0)


def test_detect_linger_skips_short_run(stage5):
    # only 2 frames qualify -- 1 second
    track = _make_track(
        frames=list(range(5)), times=[float(i) for i in range(5)],
        ids=[1] * 5,
        dwell_5s=[10.0, 0.5, 0.5, 10.0, 10.0],
    )
    segs = stage5.detect_linger(track, max_dwell_radius_m=2.5, min_duration_s=4.0)
    assert segs == []


def test_detect_linger_skips_moving_track(stage5):
    track = _make_track(
        frames=list(range(10)), times=[float(i) for i in range(10)],
        ids=[1] * 10,
        dwell_5s=[8.0] * 10,
    )
    assert stage5.detect_linger(track, max_dwell_radius_m=2.5, min_duration_s=4.0) == []


# ---------------------------------------------------------------------------
# detect_pure_flow
# ---------------------------------------------------------------------------

def test_detect_pure_flow_finds_straight_fast_run(stage5):
    # 10 frames, speed=5.0 constant, heading_change=0 throughout
    track = _make_track(
        frames=list(range(10)), times=[float(i) for i in range(10)],
        ids=[3] * 10,
        speed_mps=[5.0] * 10,
        heading_change=[0.0] * 10,
    )
    segs = stage5.detect_pure_flow(
        track, min_speed_mps=3.0, min_duration_s=2.0,
        max_total_heading_change_deg=180.0)
    assert len(segs) == 1
    assert segs[0]["behavior_label"] == "pure_flow"
    assert segs[0]["primary_id"] == 3


def test_detect_pure_flow_skips_zigzag(stage5):
    # speed is high but heading changes radically each step
    n = 10
    track = _make_track(
        frames=list(range(n)), times=[float(i) for i in range(n)],
        ids=[4] * n,
        speed_mps=[5.0] * n,
        heading_change=[0.0] + [3.0] * (n - 1),  # ~172 deg per step, accumulates fast
    )
    assert stage5.detect_pure_flow(
        track, min_speed_mps=3.0, min_duration_s=2.0,
        max_total_heading_change_deg=90.0) == []


def test_detect_pure_flow_skips_slow_run(stage5):
    track = _make_track(
        frames=list(range(10)), times=[float(i) for i in range(10)],
        ids=[5] * 10,
        speed_mps=[1.0] * 10,
    )
    assert stage5.detect_pure_flow(
        track, min_speed_mps=3.0, min_duration_s=2.0,
        max_total_heading_change_deg=180.0) == []


# ---------------------------------------------------------------------------
# detect_pair_conversation
# ---------------------------------------------------------------------------

def test_detect_pair_conversation_finds_close_pair(stage5):
    """Two tracks side by side (1m apart), both small dwell, for 8 seconds."""
    n = 8
    frames = list(range(n))
    times = [float(i) for i in range(n)]
    a = _make_track(
        frames=frames, times=times, ids=[1] * n,
        x_ground=[0.0] * n, y_ground=[0.0] * n,
        dwell_5s=[0.3] * n,
    )
    b = _make_track(
        frames=frames, times=times, ids=[2] * n,
        x_ground=[1.0] * n, y_ground=[0.0] * n,
        dwell_5s=[0.3] * n,
    )
    segs = stage5.detect_pair_conversation(
        a, b, radius_m=3.0, min_duration_s=5.0, max_dwell_radius_m=2.5)
    assert len(segs) == 1
    assert segs[0]["behavior_label"] == "conversation"
    assert segs[0]["participant_ids"] == [1, 2]


def test_detect_pair_conversation_skips_far_apart(stage5):
    """Same setup but tracks are 10m apart."""
    n = 8
    frames = list(range(n))
    times = [float(i) for i in range(n)]
    a = _make_track(
        frames=frames, times=times, ids=[1] * n,
        x_ground=[0.0] * n, y_ground=[0.0] * n,
        dwell_5s=[0.3] * n,
    )
    b = _make_track(
        frames=frames, times=times, ids=[2] * n,
        x_ground=[10.0] * n, y_ground=[0.0] * n,
        dwell_5s=[0.3] * n,
    )
    assert stage5.detect_pair_conversation(
        a, b, radius_m=3.0, min_duration_s=5.0, max_dwell_radius_m=2.5) == []


def test_detect_pair_conversation_skips_one_moving(stage5):
    """Close pair, but one of them has high dwell radius (i.e., is moving)."""
    n = 8
    frames = list(range(n))
    times = [float(i) for i in range(n)]
    a = _make_track(
        frames=frames, times=times, ids=[1] * n,
        x_ground=[0.0] * n, y_ground=[0.0] * n,
        dwell_5s=[0.3] * n,
    )
    b = _make_track(
        frames=frames, times=times, ids=[2] * n,
        x_ground=[1.0] * n, y_ground=[0.0] * n,
        dwell_5s=[8.0] * n,  # moving
    )
    assert stage5.detect_pair_conversation(
        a, b, radius_m=3.0, min_duration_s=5.0, max_dwell_radius_m=2.5) == []


def test_detect_pair_conversation_no_overlap(stage5):
    """Tracks present in disjoint frame ranges."""
    a = _make_track(
        frames=[0, 1, 2], times=[0.0, 1.0, 2.0], ids=[1] * 3,
        dwell_5s=[0.3] * 3,
    )
    b = _make_track(
        frames=[10, 11, 12], times=[10.0, 11.0, 12.0], ids=[2] * 3,
        dwell_5s=[0.3] * 3,
    )
    assert stage5.detect_pair_conversation(
        a, b, radius_m=3.0, min_duration_s=5.0, max_dwell_radius_m=2.5) == []
