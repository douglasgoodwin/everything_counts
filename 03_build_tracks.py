"""Stage 3: trajectory canonicalization.

Turns raw per-frame instance records from stage 2 into a clean trajectory
table. For each track:
  - compute a stable anchor point per detection (bottom-center of bbox, a
    reasonable proxy for a person's feet);
  - linearly interpolate short occlusion gaps within a track, flagged as
    `inferred`;
  - smooth (x, y) with a Savitzky-Golay filter (skipped for short tracks);
  - if `data/scene/<stem>/homography.json` exists, project anchors to the
    metric ground plane; otherwise leave `x_ground`/`y_ground` null.

Inputs:
  --video-stem NAME    identifier shared with stages 1 and 2
  data/tracks/<stem>/raw_instances.parquet         (required)
  data/scene/<stem>/homography.json                (optional)

Outputs:
  data/tracks/<stem>/trajectories.parquet
      columns: frame, time, id, class, x_img, y_img,
               x_ground, y_ground, visible, inferred
  data/tracks/<stem>/track_summary.json
      per-track stats: n_frames, n_observed, n_inferred, first/last frame, duration_sec
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl


def anchor_from_bbox(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
    """Bottom-center of bbox — a reasonable proxy for a person's ground contact."""
    return (x1 + x2) / 2.0, y2


def interpolate_gaps(frames: list[int], xs: np.ndarray, ys: np.ndarray,
                     max_gap_frames: int):
    """Densify a track over its observed frame range.

    Returns (dense_frames, dense_x, dense_y, inferred_mask) where dense_*
    arrays cover every frame from min(frames) to max(frames) that is either
    observed or sits inside a gap of at most max_gap_frames missing frames.
    Frames inside larger gaps are dropped; inferred_mask flags the
    interpolated ones.
    """
    if len(frames) == 0:
        return np.array([], dtype=int), np.array([]), np.array([]), np.array([], dtype=bool)

    first, last = frames[0], frames[-1]
    n = last - first + 1
    dense_x = np.full(n, np.nan)
    dense_y = np.full(n, np.nan)
    for t, x, y in zip(frames, xs, ys):
        idx = t - first
        dense_x[idx] = x
        dense_y[idx] = y

    inferred = np.zeros(n, dtype=bool)
    observed_idx = np.where(~np.isnan(dense_x))[0]
    for i in range(len(observed_idx) - 1):
        a, b = observed_idx[i], observed_idx[i + 1]
        gap = b - a - 1
        if gap == 0 or gap > max_gap_frames:
            continue
        for j in range(1, gap + 1):
            alpha = j / (gap + 1)
            dense_x[a + j] = dense_x[a] * (1 - alpha) + dense_x[b] * alpha
            dense_y[a + j] = dense_y[a] * (1 - alpha) + dense_y[b] * alpha
            inferred[a + j] = True

    keep = ~np.isnan(dense_x)
    dense_frames = np.arange(first, last + 1)
    return dense_frames[keep], dense_x[keep], dense_y[keep], inferred[keep]


def smooth_savgol(xs: np.ndarray, ys: np.ndarray, window: int, order: int):
    """Savitzky-Golay smooth. Returns inputs unchanged if track is too short."""
    if len(xs) < window or window <= order:
        return xs, ys
    from scipy.signal import savgol_filter
    return savgol_filter(xs, window, order), savgol_filter(ys, window, order)


def load_homography(stem: str) -> np.ndarray | None:
    path = Path("data/scene") / stem / "homography.json"
    if not path.exists():
        return None
    return np.array(json.loads(path.read_text())["homography"], dtype=np.float64)


def load_region_polygons(stem: str, labels: list[str]) -> list[np.ndarray]:
    """Return scene polygons whose label is in `labels`, as (N,2) vertex arrays."""
    path = Path("data/scene") / stem / "polygons.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    return [np.asarray(p["vertices"], dtype=np.float64)
            for p in data.get("polygons", []) if p["label"] in labels]


def points_in_polygon(xs: np.ndarray, ys: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon test. Returns a bool mask over points."""
    n = len(poly)
    inside = np.zeros(len(xs), dtype=bool)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        crosses = ((yi > ys) != (yj > ys)) & (
            xs < (xj - xi) * (ys - yi) / (yj - yi + 1e-12) + xi)
        inside ^= crosses
        j = i
    return inside


def is_static_in_region(track: pl.DataFrame, polys: list[np.ndarray], *,
                        move_thresh_px: float, inside_frac: float) -> bool:
    """True if the track barely moves and mostly sits inside one of `polys`.

    Used to drop static false-positive vehicle detections that land on market
    stalls: the anchor's spatial span is tiny and most anchors fall inside a
    stall polygon. A real moving vehicle has a large span; a real parked car
    sits outside the stall polygons (e.g. in the roadway), so neither is hit.
    """
    if not polys:
        return False
    xs = (track["x1"].to_numpy() + track["x2"].to_numpy()) / 2.0
    ys = track["y2"].to_numpy()
    if len(xs) < 2:
        return False
    span = max(xs.max() - xs.min(), ys.max() - ys.min())
    if span >= move_thresh_px:
        return False
    inside_any = np.zeros(len(xs), dtype=bool)
    for poly in polys:
        inside_any |= points_in_polygon(xs, ys, poly)
    return inside_any.mean() >= inside_frac


def project_ground(H: np.ndarray, xs: np.ndarray, ys: np.ndarray):
    """Apply 3x3 homography to (xs, ys); returns ground-plane (xg, yg)."""
    pts = np.stack([xs, ys, np.ones_like(xs)], axis=0)
    proj = H @ pts
    return proj[0] / proj[2], proj[1] / proj[2]


def build_track(track: pl.DataFrame, H: np.ndarray | None, *,
                max_gap_frames: int, smooth_window: int, smooth_order: int):
    """Densify, smooth, and project one track. Returns a list of row dicts."""
    track = track.sort("frame")
    cls = track["class"][0]
    track_id = int(track["id"][0])
    frames_obs = track["frame"].to_numpy()
    times_obs = track["time"].to_numpy()
    xs_obs = ((track["x1"].to_numpy() + track["x2"].to_numpy()) / 2.0)
    ys_obs = track["y2"].to_numpy()

    dense_frames, dense_x, dense_y, inferred = interpolate_gaps(
        frames_obs.tolist(), xs_obs, ys_obs, max_gap_frames)
    if len(dense_frames) == 0:
        return []

    sm_x, sm_y = smooth_savgol(dense_x, dense_y, smooth_window, smooth_order)

    if H is not None:
        xg, yg = project_ground(H, sm_x, sm_y)
    else:
        xg = np.full_like(sm_x, np.nan)
        yg = np.full_like(sm_y, np.nan)

    # interpolate time linearly from observed (frame, time) pairs
    if len(frames_obs) >= 2 and frames_obs[-1] != frames_obs[0]:
        dt = (times_obs[-1] - times_obs[0]) / (frames_obs[-1] - frames_obs[0])
    else:
        dt = 0.0
    dense_times = times_obs[0] + (dense_frames - frames_obs[0]) * dt

    return [{
        "frame": int(dense_frames[i]),
        "time": float(dense_times[i]),
        "id": track_id,
        "class": cls,
        "x_img": float(sm_x[i]),
        "y_img": float(sm_y[i]),
        "x_ground": float(xg[i]) if not np.isnan(xg[i]) else None,
        "y_ground": float(yg[i]) if not np.isnan(yg[i]) else None,
        "visible": bool(not inferred[i]),
        "inferred": bool(inferred[i]),
    } for i in range(len(dense_frames))]


def main(args: argparse.Namespace) -> int:
    stem = args.video_stem
    raw_path = Path("data/tracks") / stem / "raw_instances.parquet"
    if not raw_path.exists():
        print(f"raw instances not found: {raw_path}", file=sys.stderr)
        print(f"  run stage 2 first: python 02_run_vis.py infer --video data/video/{stem}.mp4 ...",
              file=sys.stderr)
        return 1

    raw = pl.read_parquet(raw_path)
    print(f"loaded {len(raw)} instance rows from {raw_path}")

    raw = raw.filter(pl.col("id") >= 0)
    track_ids = sorted(raw["id"].unique().to_list())
    print(f"  {len(track_ids)} tracked ids")

    H = load_homography(stem)
    if H is not None:
        print(f"  loaded homography from data/scene/{stem}/homography.json")
    else:
        print("  no homography found; x_ground/y_ground will be null")

    stall_polys = ([] if args.no_stall_filter
                   else load_region_polygons(stem, args.stall_labels))
    stall_classes = set(args.stall_classes)
    if stall_polys:
        print(f"  stall filter: dropping static {sorted(stall_classes)} inside "
              f"{args.stall_labels} ({len(stall_polys)} polygon(s))")

    out_records: list[dict] = []
    n_dropped = 0
    for track_id in track_ids:
        track = raw.filter(pl.col("id") == track_id)
        if len(track) < args.min_track_length:
            continue
        if (track["class"][0] in stall_classes
                and is_static_in_region(track, stall_polys,
                                        move_thresh_px=args.stall_move_thresh,
                                        inside_frac=args.stall_inside_frac)):
            n_dropped += 1
            continue
        out_records.extend(build_track(
            track, H,
            max_gap_frames=args.max_gap_frames,
            smooth_window=args.smooth_window,
            smooth_order=args.smooth_order,
        ))

    if stall_polys and n_dropped:
        print(f"  dropped {n_dropped} static in-stall vehicle track(s)")

    if not out_records:
        print("no tracks survived filtering", file=sys.stderr)
        return 1

    df = pl.DataFrame(out_records, schema_overrides={
        "x_ground": pl.Float64,
        "y_ground": pl.Float64,
    })
    out_path = Path("data/tracks") / stem / "trajectories.parquet"
    df.write_parquet(out_path)
    print(f"wrote {out_path} ({len(df)} rows, {df['id'].n_unique()} tracks)")

    summary = []
    for tid in sorted(df["id"].unique().to_list()):
        t = df.filter(pl.col("id") == tid)
        summary.append({
            "id": int(tid),
            "class": t["class"][0],
            "n_frames": len(t),
            "n_observed": int(t["visible"].sum()),
            "n_inferred": int(t["inferred"].sum()),
            "first_frame": int(t["frame"].min()),
            "last_frame": int(t["frame"].max()),
            "duration_sec": float(t["time"].max() - t["time"].min()),
        })
    summary_path = out_path.with_name("track_summary.json")
    summary_path.write_text(json.dumps({"tracks": summary}, indent=2))
    print(f"wrote {summary_path}")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video-stem", required=True,
                   help="shared identifier for this clip (e.g. kidsyard)")
    p.add_argument("--min-track-length", type=int, default=3,
                   help="drop tracks with fewer observed frames than this (default: 3)")
    p.add_argument("--max-gap-frames", type=int, default=8,
                   help="fill within-track gaps up to this many frames (default: 8)")
    p.add_argument("--smooth-window", type=int, default=5,
                   help="Savitzky-Golay window size; odd integer (default: 5)")
    p.add_argument("--smooth-order", type=int, default=2,
                   help="Savitzky-Golay polynomial order (default: 2)")
    p.add_argument("--no-stall-filter", action="store_true",
                   help="disable dropping static vehicle tracks inside market_stall polygons")
    p.add_argument("--stall-labels", nargs="+", default=["market_stall"],
                   help="polygon labels treated as stalls (default: market_stall)")
    p.add_argument("--stall-classes", nargs="+", default=["car", "truck"],
                   help="detection classes the stall filter targets (default: car truck)")
    p.add_argument("--stall-move-thresh", type=float, default=20.0,
                   help="max anchor span (px) to count a track as static (default: 20)")
    p.add_argument("--stall-inside-frac", type=float, default=0.6,
                   help="min fraction of anchors inside a stall polygon to drop (default: 0.6)")
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(main(parse_args()) or 0)
