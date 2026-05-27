"""Overlay video: draw a colored dot on each detected person's face.

Recovers the slice that stage 2 inferred against by reading the slice
parameters from run_metadata.json next to the parquet, re-extracting via
ffmpeg, then drawing per-frame face dots. Dot color encodes the person's
state at that frame (resting / walking / running) from stage 4's features.

If trajectories.parquet exists and --trails is passed, also draws per-track
trails colored by track ID.

Outputs:
  renders/<stem>_raw_overlay.mp4    full overlay video
  renders/<stem>_raw_overlay.png    snapshot of the most-populated frame

Usage:
  python visualize_raw.py --video-stem kidsyard --trails
  python visualize_raw.py --video-stem kidsyard --running-mps 5.0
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


def color_for_id(track_id: int) -> tuple[int, int, int]:
    """Distinct BGR per track ID via golden-ratio hue stepping."""
    hue = int(((track_id * 137) % 360) / 2)  # OpenCV HSV hue is 0..179
    hsv = np.uint8([[[hue, 220, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return tuple(int(c) for c in bgr[0, 0])


# BGR (OpenCV order)
STATE_COLORS = {
    "resting": (40, 165, 245),    # orange
    "walking": (110, 200, 80),    # green
    "running": (60, 60, 230),     # red
    "unknown": (180, 180, 180),   # grey
}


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


def draw_overlay(frame: np.ndarray, rows: pl.DataFrame, state_lookup: dict) -> np.ndarray:
    """Draw a colored face dot per detection. State -> color mapping; size
    scales with bbox height so distant people get smaller dots."""
    for r in rows.iter_rows(named=True):
        x1, y1, x2, y2 = int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])
        cx = (x1 + x2) // 2
        face_y = int(y1 + 0.10 * (y2 - y1))  # roughly on the face
        radius = max(6, min(int((y2 - y1) * 0.10), 24))

        state = state_lookup.get((r["frame"], r["id"]), "unknown")
        color = STATE_COLORS[state]
        cv2.circle(frame, (cx, face_y), radius, color, -1, cv2.LINE_AA)
    return frame


def draw_trails(frame: np.ndarray, frame_idx: int, traj_by_id: dict, trail_frames: int) -> np.ndarray:
    """For each active track, draw the last `trail_frames` smoothed anchor
    positions as a polyline ending at a filled marker at the current frame.
    Inferred segments render dashed (drawn as a series of short dots)."""
    for track_id, rows in traj_by_id.items():
        # rows is sorted by frame: list of (frame, x, y, inferred)
        # find indices within [frame_idx - trail_frames, frame_idx]
        seg = [r for r in rows if frame_idx - trail_frames <= r[0] <= frame_idx]
        if not seg:
            continue
        color = color_for_id(track_id)
        for i in range(1, len(seg)):
            f0, x0, y0, inf0 = seg[i - 1]
            f1, x1, y1, inf1 = seg[i]
            if inf1:
                # dotted: a single tiny circle midway
                mx, my = int((x0 + x1) / 2), int((y0 + y1) / 2)
                cv2.circle(frame, (mx, my), 1, color, -1, cv2.LINE_AA)
            else:
                cv2.line(frame, (int(x0), int(y0)), (int(x1), int(y1)),
                         color, 2, cv2.LINE_AA)
        # head marker at the last point
        fh, xh, yh, infh = seg[-1]
        if fh == frame_idx:
            cv2.circle(frame, (int(xh), int(yh)), 5, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (int(xh), int(yh)), 5, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video-stem", help="resolve --tracks and --out from this stem")
    p.add_argument("--tracks", help="path to raw_instances.parquet")
    p.add_argument("--out", help="output mp4 path")
    p.add_argument("--video", help="override source video path (default: from run_metadata.json)")
    p.add_argument("--trails", action="store_true",
                   help="overlay smoothed trajectories from trajectories.parquet (stage 3)")
    p.add_argument("--trail-frames", type=int, default=8,
                   help="length of the trajectory trail in frames (default: 8)")
    p.add_argument("--running-mps", type=float, default=4.0,
                   help="speed threshold (m/s) above which state is 'running' (default: 4.0)")
    args = p.parse_args()

    if args.video_stem:
        tracks = Path(args.tracks or f"data/tracks/{args.video_stem}/raw_instances.parquet")
        out = Path(args.out or f"renders/{args.video_stem}_raw_overlay.mp4")
    else:
        if not args.tracks or not args.out:
            p.error("provide either --video-stem or both --tracks and --out")
        tracks = Path(args.tracks)
        out = Path(args.out)

    if not tracks.exists():
        print(f"tracks not found: {tracks}", file=sys.stderr)
        return 1

    meta_path = tracks.with_name("run_metadata.json")
    if not meta_path.exists():
        print(f"metadata not found: {meta_path}", file=sys.stderr)
        return 1
    meta = json.loads(meta_path.read_text())
    source_video = Path(args.video or meta["source_video"])

    df = pl.read_parquet(tracks)
    n_frames_with_data = df["frame"].n_unique()
    print(f"loaded {len(df)} instance rows across {n_frames_with_data} frames")

    state_lookup: dict[tuple[int, int], str] = {}
    features_path = tracks.with_name("features.parquet")
    if features_path.exists():
        feat = pl.read_parquet(features_path)
        for r in feat.iter_rows(named=True):
            state_lookup[(int(r["frame"]), int(r["id"]))] = classify_state(
                float(r["speed_mps"]), bool(r["is_stationary"]), args.running_mps)
        print(f"loaded states from {features_path}: "
              f"resting={sum(1 for v in state_lookup.values() if v == 'resting')}  "
              f"walking={sum(1 for v in state_lookup.values() if v == 'walking')}  "
              f"running={sum(1 for v in state_lookup.values() if v == 'running')}")
    else:
        print(f"no features.parquet; all dots will render as 'unknown' grey")

    traj_by_id: dict[int, list[tuple[int, float, float, bool]]] = {}
    if args.trails:
        traj_path = tracks.with_name("trajectories.parquet")
        if not traj_path.exists():
            print(f"--trails requested but {traj_path} not found; "
                  "run 03_build_tracks.py first", file=sys.stderr)
            return 1
        traj = pl.read_parquet(traj_path).sort(["id", "frame"])
        print(f"loaded {len(traj)} trajectory rows across {traj['id'].n_unique()} tracks")
        for r in traj.iter_rows(named=True):
            traj_by_id.setdefault(int(r["id"]), []).append(
                (int(r["frame"]), float(r["x_img"]), float(r["y_img"]), bool(r["inferred"])))

    if meta.get("sliced"):
        tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        slice_path = Path(tmp.name)
        tmp.close()
        print(f"recreating slice (start={meta.get('start_sec')}, "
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

    by_frame: dict[int, pl.DataFrame] = {}
    for k, sub in df.partition_by("frame", as_dict=True).items():
        key = k[0] if isinstance(k, tuple) else k
        by_frame[int(key)] = sub

    counts = {fr: len(sub) for fr, sub in by_frame.items()}
    best_frame = max(counts, key=counts.get) if counts else None

    out.parent.mkdir(parents=True, exist_ok=True)
    # Encode via ffmpeg (libx264 / yuv420p): OpenCV's mp4v fourcc produces files
    # QuickTime/Preview won't decode correctly on modern macOS.
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "bgr24",
        "-r", f"{fps}",
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
        "-movflags", "+faststart",
        str(out),
    ]
    try:
        writer_proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE,
                                       stderr=subprocess.PIPE)
    except FileNotFoundError:
        print("ffmpeg not found on PATH", file=sys.stderr)
        return 1

    preview_png = out.with_suffix(".png")
    preview_written = False

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rows = by_frame.get(frame_idx)
            if rows is not None:
                frame = draw_overlay(frame, rows, state_lookup)
            if traj_by_id:
                frame = draw_trails(frame, frame_idx, traj_by_id, args.trail_frames)
            cv2.putText(frame, f"frame {frame_idx}",
                        (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"frame {frame_idx}",
                        (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 0), 1, cv2.LINE_AA)
            writer_proc.stdin.write(frame.tobytes())
            if frame_idx == best_frame:
                cv2.imwrite(str(preview_png), frame)
                preview_written = True
            frame_idx += 1
    finally:
        cap.release()
        try:
            writer_proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        writer_proc.wait()
        if writer_proc.returncode != 0:
            err = writer_proc.stderr.read().decode("utf-8", errors="replace")
            print(f"ffmpeg encode failed (rc={writer_proc.returncode}):\n{err}",
                  file=sys.stderr)
        if cleanup_slice:
            try:
                slice_path.unlink()
            except OSError:
                pass

    print(f"wrote {out} ({frame_idx} frames, {width}x{height} @ {fps:.1f} fps)")
    if preview_written:
        print(f"wrote {preview_png}  (frame {best_frame}, {counts[best_frame]} instances)")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
