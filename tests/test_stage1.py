"""Tests for stage 1: scene calibration."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# scene_dir
# ---------------------------------------------------------------------------

def test_scene_dir_from_relative_path(stage1):
    assert stage1.scene_dir(Path("data/video/kidsyard.mp4")) == Path("data/scene/kidsyard")


def test_scene_dir_from_absolute_path(stage1):
    assert stage1.scene_dir(Path("/tmp/clips/foo.mov")) == Path("data/scene/foo")


# ---------------------------------------------------------------------------
# parse_world_coords
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("1.5 2.0", (1.5, 2.0)),
    ("1.5,2.0", (1.5, 2.0)),
    ("1.5, 2.0", (1.5, 2.0)),
    ("  -3 4.25  ", (-3.0, 4.25)),
    ("0 0", (0.0, 0.0)),
    ("1e-3 -2E2", (1e-3, -200.0)),
])
def test_parse_world_coords_accepts(stage1, raw, expected):
    assert stage1.parse_world_coords(raw) == expected


@pytest.mark.parametrize("raw", [
    "",
    "1",
    "1 2 3",
    "foo bar",
    "1.5,bar",
    "x y",
    ",",
])
def test_parse_world_coords_rejects(stage1, raw):
    assert stage1.parse_world_coords(raw) is None


# ---------------------------------------------------------------------------
# compute_homography
# ---------------------------------------------------------------------------

def test_compute_homography_identity(stage1):
    """If pixel coords == world coords, H reduces to identity (up to scale)."""
    pts = [(0, 0), (100, 0), (0, 100), (100, 100), (50, 50)]
    H, errors = stage1.compute_homography(pts, pts)

    assert H is not None
    normed = H / H[2, 2]
    np.testing.assert_allclose(normed, np.eye(3), atol=1e-6)
    assert errors.max() < 1e-6


def test_compute_homography_recovers_known_transform(stage1):
    """Apply a known projective transform; verify the solver recovers it."""
    pts_px = np.array(
        [(10, 10), (200, 15), (15, 180), (210, 190), (100, 100)],
        dtype=np.float64,
    )
    H_true = np.array([
        [0.020, 0.001, -0.10],
        [0.0005, 0.018, 0.20],
        [1e-5, 5e-5, 1.0],
    ])
    src_h = np.hstack([pts_px, np.ones((len(pts_px), 1))])
    proj = (H_true @ src_h.T).T
    pts_world = proj[:, :2] / proj[:, 2:3]

    H, errors = stage1.compute_homography(pts_px.tolist(), pts_world.tolist())

    assert H is not None
    assert errors.max() < 1e-6


# ---------------------------------------------------------------------------
# cmd_frame
# ---------------------------------------------------------------------------

def _write_synthetic_video(path: Path, n_frames: int = 10, w: int = 64, h: int = 48, fps: int = 30):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert writer.isOpened(), f"could not open VideoWriter for {path}"
    for i in range(n_frames):
        frame = np.full((h, w, 3), i * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_cmd_frame_writes_reference_png(stage1, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "clip.mp4"
    _write_synthetic_video(video, n_frames=10)

    rc = stage1.cmd_frame(argparse.Namespace(video=str(video), frame=3))

    assert rc == 0
    out = tmp_path / "data" / "scene" / "clip" / "reference_frame.png"
    assert out.exists()
    img = cv2.imread(str(out))
    assert img.shape == (48, 64, 3)


def test_cmd_frame_missing_video(stage1, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    rc = stage1.cmd_frame(argparse.Namespace(video=str(tmp_path / "missing.mp4"), frame=0))

    assert rc == 1
    assert "could not open" in capsys.readouterr().err


def test_cmd_frame_out_of_range(stage1, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "clip.mp4"
    _write_synthetic_video(video, n_frames=5)

    rc = stage1.cmd_frame(argparse.Namespace(video=str(video), frame=999))

    assert rc == 1
    assert "out of range" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# JSON round-trip for polygons.json (the format stage 4/5 will read)
# ---------------------------------------------------------------------------

def test_polygons_json_round_trip(stage1, tmp_path):
    """Stage 5 will consume polygons.json; pin its shape."""
    payload = {
        "polygons": [
            {"label": "play_surface", "vertices": [[10, 10], [200, 10], [200, 200], [10, 200]]},
            {"label": "sitting_edge", "vertices": [[50, 300], [400, 300], [400, 320]]},
        ]
    }
    path = tmp_path / "polygons.json"
    path.write_text(json.dumps(payload))

    loaded = json.loads(path.read_text())
    assert loaded == payload
    # all labels must be in the known set
    for poly in loaded["polygons"]:
        assert poly["label"] in stage1.POLYGON_LABELS
        assert len(poly["vertices"]) >= 3


# ---------------------------------------------------------------------------
# parse_latlon (Google Earth DMS + decimal)
# ---------------------------------------------------------------------------

def _close(a, b, tol=1e-6):
    return abs(a[0] - b[0]) < tol and abs(a[1] - b[1]) < tol


def test_parse_latlon_dms_lat_first(stage1):
    assert _close(stage1.parse_latlon("48°49'47.64\"N 2°22'04.96\"E"),
                  (48.8299, 2.3680444444444446))


def test_parse_latlon_dms_lon_first(stage1):
    """Order-independent: the hemisphere letters disambiguate lat vs lon."""
    assert _close(stage1.parse_latlon("2°22'04.96\"E 48°49'47.64\"N"),
                  (48.8299, 2.3680444444444446))


def test_parse_latlon_southern_western_are_negative(stage1):
    assert _close(stage1.parse_latlon("48°49'47.64\"S 2°22'04.96\"W"),
                  (-48.8299, -2.3680444444444446))


def test_parse_latlon_degrees_minutes_only(stage1):
    assert _close(stage1.parse_latlon("48°49.794'N 2°22.0827'E"),
                  (48.8299, 2.368045))


@pytest.mark.parametrize("raw, expected", [
    ("48.8299 2.3680", (48.8299, 2.3680)),
    ("48.8299, -2.3680", (48.8299, -2.3680)),
])
def test_parse_latlon_decimal_fallback(stage1, raw, expected):
    assert stage1.parse_latlon(raw) == expected


@pytest.mark.parametrize("raw", ["", "garbage", "48°N"])
def test_parse_latlon_rejects(stage1, raw):
    assert stage1.parse_latlon(raw) is None


# ---------------------------------------------------------------------------
# latlon_to_local_m
# ---------------------------------------------------------------------------

def test_latlon_to_local_m_origin_is_zero(stage1):
    origin = (48.8299, 2.3680)
    out = stage1.latlon_to_local_m([origin], origin)
    assert _close(out[0], (0.0, 0.0))


def test_latlon_to_local_m_axes(stage1):
    """+lon -> +east (x), +lat -> +north (y); ~111 km per degree of latitude."""
    origin = (48.8299, 2.3680)
    east, north = stage1.latlon_to_local_m(
        [(origin[0], origin[1] + 0.001), (origin[0] + 0.001, origin[1])], origin)
    assert east[0] > 0 and abs(east[1]) < 1e-6      # east of origin, no northing
    assert north[1] > 0 and abs(north[0]) < 1e-6    # north of origin, no easting
    # 0.001 degree of latitude is ~111 m
    assert 100.0 < north[1] < 120.0


def test_latlon_to_local_m_recovers_metric_scale(stage1):
    """A known small offset projects to the expected metric distance."""
    import math
    origin = (48.8299, 2.3680)
    # 0.0009° lat ~ 100 m north
    (_, north_m), = stage1.latlon_to_local_m([(origin[0] + 0.0009, origin[1])], origin)
    assert math.isclose(north_m, 6378137.0 * math.radians(0.0009), rel_tol=1e-9)
