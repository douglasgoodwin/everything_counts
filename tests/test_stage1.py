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
