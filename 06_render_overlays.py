"""Stage 6: overlay rendering.

Renders an mp4 of the source video slice with one of two overlay styles:

  --style faces     (default)
      Solid colored face dot per detection, colored by state from stage 4's
      features (resting=orange, walking=green, running=red). Optional
      per-track trails from trajectories.parquet.

  --style artfilm
      Whyte-style symbolic overlays driven by stage 5 segments:
        - linger        soft orange glow at the lingerer's position
        - conversation  yellow halos around each participant + connecting line
        - pure_flow     thin cyan trace from segment start to current frame
      Background tracks render as a small dim anchor dot.

  --style both
      Both layers stacked: artfilm symbols (under) + state-colored face dots (over).

Inputs (resolved from data/tracks/<stem>/ and data/behaviors/<stem>/):
  raw_instances.parquet, features.parquet      (faces, both)
  trajectories.parquet                         (any --trails; artfilm flow trace)
  segments.parquet                             (artfilm, both)
  run_metadata.json                            (slice params for ffmpeg)

Output:
  renders/<stem>_<style>.mp4
  renders/<stem>_<style>.png   (snapshot of the most-active frame)
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import polars as pl


# Face-dot palette (BGR)
STATE_COLORS = {
    "resting": (40, 165, 245),    # orange
    "walking": (110, 200, 80),    # green
    "running": (60, 60, 230),     # red
    "unknown": (180, 180, 180),   # grey
}

# Artfilm palette (BGR)
LINGER_COLOR = (40, 165, 245)        # warm orange
CONVERSATION_COLOR = (40, 220, 255)  # yellow
FLOW_COLOR = (210, 200, 80)          # cool cyan-teal
BACKGROUND_DOT_COLOR = (230, 230, 230)


def color_for_id(track_id: int) -> tuple[int, int, int]:
    """Per-track BGR via golden-ratio hue stepping (used for trails)."""
    hue = int(((track_id * 137) % 360) / 2)
    hsv = np.uint8([[[hue, 220, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return tuple(int(c) for c in bgr[0, 0])


def classify_state(speed_mps: float, is_stationary: bool, running_mps: float) -> str:
    if is_stationary:
        return "resting"
    if speed_mps >= running_mps:
        return "running"
    return "walking"


def reslice(source: Path, dst: Path, start_sec, end_sec, target_fps) -> None:
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if start_sec is not None:
        cmd += ["-ss", f"{start_sec}"]
    cmd += ["-i", str(source)]
    if end_sec is not None:
        duration = end_sec - (start_sec or 0.0)
        cmd += ["-t", f"{duration}"]
    if target_fps is not None:
        cmd += ["-r", f"{target_fps}"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-an", str(dst)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def probe_display_aspect(video: Path) -> str | None:
    """Display aspect ratio (e.g. '16:9') if the source has non-square pixels.

    Anamorphic sources (like the 720x480 SAR 32:27 market clip) are processed at
    their stored pixel size but should be *displayed* at their DAR. Returns the
    DAR string to tag the render with, or None for square-pixel sources.
    """
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=sample_aspect_ratio,display_aspect_ratio",
             "-of", "default=noprint_wrappers=1", str(video)],
            check=True, capture_output=True, text=True).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    sar = dar = None
    for line in out.splitlines():
        if line.startswith("sample_aspect_ratio="):
            sar = line.split("=", 1)[1].strip()
        elif line.startswith("display_aspect_ratio="):
            dar = line.split("=", 1)[1].strip()
    if sar in (None, "", "1:1", "0:1") or not dar or dar == "0:1":
        return None  # square pixels: nothing to correct
    return dar


def open_h264_writer(out: Path, width: int, height: int, fps: float,
                     display_aspect: str | None = None):
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "bgr24",
        "-r", f"{fps}",
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
    ]
    if display_aspect:
        cmd += ["-aspect", display_aspect]
    cmd += ["-movflags", "+faststart", str(out)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


# -------- face-dot rendering --------

def draw_face_dots(frame: np.ndarray, raw_rows: pl.DataFrame, state_lookup: dict) -> np.ndarray:
    for r in raw_rows.iter_rows(named=True):
        x1, y1, x2, y2 = int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])
        cx = (x1 + x2) // 2
        face_y = int(y1 + 0.10 * (y2 - y1))
        radius = max(6, min(int((y2 - y1) * 0.10), 24))
        state = state_lookup.get((r["frame"], r["id"]), "unknown")
        color = STATE_COLORS[state]
        cv2.circle(frame, (cx, face_y), radius, color, -1, cv2.LINE_AA)
    return frame


def draw_trails(frame: np.ndarray, frame_idx: int,
                traj_by_id: dict, trail_frames: int) -> np.ndarray:
    for track_id, rows in traj_by_id.items():
        seg = [r for r in rows if frame_idx - trail_frames <= r[0] <= frame_idx]
        if not seg:
            continue
        color = color_for_id(track_id)
        for i in range(1, len(seg)):
            f0, x0, y0, inf0 = seg[i - 1]
            f1, x1, y1, inf1 = seg[i]
            if inf1:
                mx, my = int((x0 + x1) / 2), int((y0 + y1) / 2)
                cv2.circle(frame, (mx, my), 1, color, -1, cv2.LINE_AA)
            else:
                cv2.line(frame, (int(x0), int(y0)), (int(x1), int(y1)),
                         color, 2, cv2.LINE_AA)
        fh, xh, yh, _ = seg[-1]
        if fh == frame_idx:
            cv2.circle(frame, (int(xh), int(yh)), 5, color, -1, cv2.LINE_AA)
    return frame


# -------- artfilm rendering --------

def draw_glow(frame, x, y, radius, color, intensity):
    h, w = frame.shape[:2]
    pad = int(radius * 2.5)
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + pad), min(h, y + pad)
    if x1 <= x0 or y1 <= y0:
        return frame
    local = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
    cv2.circle(local, (x - x0, y - y0), radius, color, -1, cv2.LINE_AA)
    sigma = max(2.0, radius * 0.6)
    blurred = cv2.GaussianBlur(local, (0, 0), sigmaX=sigma, sigmaY=sigma)
    frame[y0:y1, x0:x1] = cv2.addWeighted(frame[y0:y1, x0:x1], 1.0,
                                          blurred, float(intensity), 0)
    return frame


def draw_halo(frame, x, y, radius, color, intensity, thickness=2):
    overlay = frame.copy()
    cv2.circle(overlay, (x, y), radius, color, thickness, cv2.LINE_AA)
    return cv2.addWeighted(overlay, float(intensity), frame, 1.0 - float(intensity), 0)


def draw_line(frame, p1, p2, color, intensity, thickness=2):
    overlay = frame.copy()
    cv2.line(overlay, p1, p2, color, thickness, cv2.LINE_AA)
    return cv2.addWeighted(overlay, float(intensity), frame, 1.0 - float(intensity), 0)


def draw_polyline(frame, points, color, intensity, thickness=2):
    if len(points) < 2:
        return frame
    overlay = frame.copy()
    arr = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(overlay, [arr], False, color, thickness, cv2.LINE_AA)
    return cv2.addWeighted(overlay, float(intensity), frame, 1.0 - float(intensity), 0)


def draw_artfilm(frame, frame_idx, present_by_id, segments_active, positions_lookup):
    for _, (x, y) in present_by_id.items():
        cv2.circle(frame, (x, y), 3, BACKGROUND_DOT_COLOR, -1, cv2.LINE_AA)

    order = {"pure_flow": 0, "conversation": 1, "linger": 2}
    for seg in sorted(segments_active, key=lambda s: order.get(s["behavior_label"], 9)):
        label = seg["behavior_label"]
        score = float(seg["behavior_score"])
        if label == "pure_flow":
            tid = seg["primary_id"]
            pts = [positions_lookup.get((f, tid))
                   for f in range(seg["start_frame"], frame_idx + 1)]
            pts = [p for p in pts if p is not None]
            frame = draw_polyline(frame, pts, FLOW_COLOR,
                                  min(0.85, 0.5 + 0.4 * score), thickness=2)
        elif label == "conversation":
            present = [positions_lookup.get((frame_idx, pid))
                       for pid in seg["participant_ids"]]
            present = [p for p in present if p is not None]
            for p in present:
                frame = draw_halo(frame, p[0], p[1], 22, CONVERSATION_COLOR,
                                  min(0.85, 0.55 + 0.3 * score))
            if len(present) >= 2:
                frame = draw_line(frame, present[0], present[1],
                                  CONVERSATION_COLOR,
                                  min(0.7, 0.4 + 0.3 * score), thickness=2)
        elif label == "linger":
            pos = positions_lookup.get((frame_idx, seg["primary_id"]))
            if pos is None:
                continue
            elapsed_frac = (frame_idx - seg["start_frame"]) / max(
                1, seg["end_frame"] - seg["start_frame"])
            radius = int(18 + 10 * min(1.0, elapsed_frac))
            frame = draw_glow(frame, pos[0], pos[1], radius, LINGER_COLOR,
                              min(0.9, 0.5 + 0.4 * score))
    return frame


# -------- main --------

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video-stem", required=True)
    p.add_argument("--style", choices=["faces", "artfilm", "both"], default="faces",
                   help="overlay style (default: faces)")
    p.add_argument("--trails", action="store_true",
                   help="for faces/both: overlay per-track trails from trajectories")
    p.add_argument("--trail-frames", type=int, default=8,
                   help="length of the trail in frames (default: 8)")
    p.add_argument("--running-mps", type=float, default=4.0,
                   help="speed threshold (m/s) above which state='running' (default: 4.0)")
    p.add_argument("--out", default=None)
    p.add_argument("--video", default=None,
                   help="override source video path (default: from run_metadata.json)")
    args = p.parse_args()

    stem = args.video_stem
    tracks_dir = Path("data/tracks") / stem
    meta_path = tracks_dir / "run_metadata.json"
    if not meta_path.exists():
        print(f"missing {meta_path}; run stage 2 first", file=sys.stderr)
        return 1
    meta = json.loads(meta_path.read_text())
    source_video = Path(args.video or meta["source_video"])
    out = Path(args.out) if args.out else Path("renders") / f"{stem}_{args.style}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)

    want_faces = args.style in ("faces", "both")
    want_artfilm = args.style in ("artfilm", "both")

    # Load inputs conditionally
    raw_by_frame: dict[int, pl.DataFrame] = {}
    state_lookup: dict[tuple[int, int], str] = {}
    traj_by_id: dict[int, list] = {}
    positions_lookup: dict[tuple[int, int], tuple[int, int]] = {}
    positions_by_frame: dict[int, dict[int, tuple[int, int]]] = {}
    segments_by_frame: dict[int, list[dict]] = {}

    if want_faces:
        raw_path = tracks_dir / "raw_instances.parquet"
        if not raw_path.exists():
            print(f"missing {raw_path}; run stage 2 first", file=sys.stderr)
            return 1
        raw = pl.read_parquet(raw_path)
        for k, sub in raw.partition_by("frame", as_dict=True).items():
            key = k[0] if isinstance(k, tuple) else k
            raw_by_frame[int(key)] = sub
        features_path = tracks_dir / "features.parquet"
        if features_path.exists():
            feat = pl.read_parquet(features_path)
            for r in feat.iter_rows(named=True):
                state_lookup[(int(r["frame"]), int(r["id"]))] = classify_state(
                    float(r["speed_mps"]), bool(r["is_stationary"]), args.running_mps)

    if args.trails or want_artfilm:
        traj_path = tracks_dir / "trajectories.parquet"
        if not traj_path.exists():
            print(f"missing {traj_path}; run stage 3 first", file=sys.stderr)
            return 1
        traj = pl.read_parquet(traj_path).sort(["id", "frame"])
        for r in traj.iter_rows(named=True):
            traj_by_id.setdefault(int(r["id"]), []).append(
                (int(r["frame"]), float(r["x_img"]), float(r["y_img"]), bool(r["inferred"])))
            positions_lookup[(int(r["frame"]), int(r["id"]))] = (
                int(r["x_img"]), int(r["y_img"]))
        for (f, i), pos in positions_lookup.items():
            positions_by_frame.setdefault(f, {})[i] = pos

    if want_artfilm:
        seg_path = Path("data/behaviors") / stem / "segments.parquet"
        if not seg_path.exists():
            print(f"missing {seg_path}; run stage 5 first", file=sys.stderr)
            return 1
        seg = pl.read_parquet(seg_path)
        segments = [{**dict(r), "participant_ids": list(r["participant_ids"])}
                    for r in seg.iter_rows(named=True)]
        for s in segments:
            for f in range(s["start_frame"], s["end_frame"] + 1):
                segments_by_frame.setdefault(f, []).append(s)

    # Recreate slice
    if meta.get("sliced"):
        tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        slice_path = Path(tmp.name)
        tmp.close()
        print(f"reslicing source video (start={meta.get('start_sec')}, "
              f"end={meta.get('end_sec')}, fps={meta.get('target_fps')})")
        reslice(source_video, slice_path,
                meta.get("start_sec"), meta.get("end_sec"), meta.get("target_fps"))
        cleanup_slice = True
    else:
        slice_path = source_video
        cleanup_slice = False

    cap = cv2.VideoCapture(str(slice_path))
    if not cap.isOpened():
        print(f"could not open {slice_path}", file=sys.stderr)
        return 1
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or meta.get("source_fps", 30.0)

    # Pick a frame to snapshot
    if want_artfilm and segments_by_frame:
        best_frame = max(segments_by_frame, key=lambda f: len(segments_by_frame[f]))
    elif want_faces and raw_by_frame:
        best_frame = max(raw_by_frame, key=lambda f: len(raw_by_frame[f]))
    else:
        best_frame = None

    display_aspect = probe_display_aspect(source_video)
    if display_aspect:
        print(f"  anamorphic source: tagging render display aspect {display_aspect}")
    writer = open_h264_writer(out, width, height, fps, display_aspect)
    preview_png = out.with_suffix(".png")
    preview_written = False

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if want_artfilm:
                frame = draw_artfilm(
                    frame, frame_idx,
                    positions_by_frame.get(frame_idx, {}),
                    segments_by_frame.get(frame_idx, []),
                    positions_lookup,
                )
            if want_faces:
                if args.trails:
                    frame = draw_trails(frame, frame_idx, traj_by_id, args.trail_frames)
                rows = raw_by_frame.get(frame_idx)
                if rows is not None:
                    frame = draw_face_dots(frame, rows, state_lookup)
            writer.stdin.write(frame.tobytes())
            if frame_idx == best_frame:
                cv2.imwrite(str(preview_png), frame)
                preview_written = True
            frame_idx += 1
    finally:
        cap.release()
        try:
            writer.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        writer.wait()
        if writer.returncode != 0:
            err = writer.stderr.read().decode("utf-8", errors="replace")
            print(f"ffmpeg encode failed (rc={writer.returncode}):\n{err}",
                  file=sys.stderr)
        if cleanup_slice:
            try:
                slice_path.unlink()
            except OSError:
                pass

    print(f"wrote {out} ({frame_idx} frames, {width}x{height} @ {fps:.1f} fps)")
    if preview_written:
        print(f"wrote {preview_png}")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
