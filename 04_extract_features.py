"""Stage 4: feature extraction.

Computes per-frame, per-track features over the trajectory table — the basis
for Whyte-style behavior rules in stage 5.

Feature families implemented in this stage:
  - Kinematics: speed (m/s), heading (rad), heading_change (rad)
  - Persistence: dwell radius over short and long windows; is_stationary flag
  - Social: nearest_neighbor_id and distance; count of neighbors within a radius

Context features (distance to scene polygons like sitting_edge or
play_feature) are deferred until polygons.json is created in stage 1.

Inputs:
  --video-stem NAME
  data/tracks/<stem>/trajectories.parquet     (required; requires non-null x_ground)

Outputs:
  data/tracks/<stem>/features.parquet
      columns: frame, time, id, class, x_ground, y_ground,
               speed_mps, heading_rad, heading_change_rad,
               dwell_radius_2s, dwell_radius_5s,
               nearest_neighbor_id, nearest_neighbor_dist,
               n_neighbors_within_radius, is_stationary
  data/tracks/<stem>/track_features_summary.json
      per-track aggregates: speed stats, dwell stats, social stats
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl


def kinematics(times: np.ndarray, xs: np.ndarray, ys: np.ndarray):
    """First-difference speed (m/s), heading (rad), and heading_change (rad).

    Lengths match the input; first frame uses backward-fill so it isn't NaN.
    Heading is undefined for zero-velocity samples and reported as NaN.
    """
    n = len(times)
    if n == 0:
        empty = np.array([])
        return empty, empty, empty
    speed = np.zeros(n)
    heading = np.full(n, np.nan)
    heading_change = np.zeros(n)
    if n < 2:
        return speed, heading, heading_change

    dx = np.diff(xs)
    dy = np.diff(ys)
    dt = np.diff(times)
    with np.errstate(divide="ignore", invalid="ignore"):
        seg_speed = np.where(dt > 0, np.sqrt(dx ** 2 + dy ** 2) / dt, 0.0)
    speed[1:] = seg_speed
    speed[0] = seg_speed[0]

    moving = (np.abs(dx) + np.abs(dy)) > 1e-9
    seg_heading = np.where(moving, np.arctan2(dy, dx), np.nan)
    heading[1:] = seg_heading
    heading[0] = seg_heading[0]

    d_heading = np.diff(heading)
    d_heading = (d_heading + np.pi) % (2 * np.pi) - np.pi
    heading_change[1:] = d_heading
    return speed, heading, heading_change


def dwell_radius(times: np.ndarray, xs: np.ndarray, ys: np.ndarray, window_s: float):
    """For each sample, the max distance from that sample to any other sample
    within ±window_s/2 seconds of it (same track). Bigger radius → moved more
    inside the window. Zero indicates the sample stood alone or didn't move.
    """
    n = len(times)
    radii = np.zeros(n)
    if n == 0:
        return radii
    half = window_s / 2.0
    for i in range(n):
        t = times[i]
        in_window = (times >= t - half) & (times <= t + half)
        if in_window.sum() < 2:
            continue
        dxs = xs[in_window] - xs[i]
        dys = ys[in_window] - ys[i]
        radii[i] = float(np.sqrt(dxs ** 2 + dys ** 2).max())
    return radii


def neighbors_at_frame(rows: list[dict], radius_m: float):
    """For tracks present in one frame, fill in nearest_neighbor_* and
    n_neighbors_within_radius for each row. Modifies rows in place.
    """
    pts = np.array([(r["x_ground"], r["y_ground"]) for r in rows])
    ids = [r["id"] for r in rows]
    n = len(rows)
    for i in range(n):
        if n == 1:
            rows[i]["nearest_neighbor_id"] = None
            rows[i]["nearest_neighbor_dist"] = None
            rows[i]["n_neighbors_within_radius"] = 0
            continue
        d = np.sqrt(((pts - pts[i]) ** 2).sum(axis=1))
        d[i] = np.inf
        j = int(np.argmin(d))
        rows[i]["nearest_neighbor_id"] = ids[j]
        rows[i]["nearest_neighbor_dist"] = float(d[j])
        finite_d = d[np.isfinite(d)]
        rows[i]["n_neighbors_within_radius"] = int((finite_d <= radius_m).sum())


def compute_features(traj: pl.DataFrame, *,
                     dwell_windows_s: list[float],
                     stationary_speed_mps: float,
                     neighbor_radius_m: float) -> pl.DataFrame:
    """Compute per-frame, per-track features over the trajectory table."""
    if traj["x_ground"].null_count() == len(traj):
        raise ValueError("x_ground/y_ground are all null; stage 4 needs homography from stage 1")

    rows: list[dict] = []
    for tid in sorted(traj["id"].unique().to_list()):
        track = traj.filter(pl.col("id") == tid).sort("frame")
        times = track["time"].to_numpy()
        xs = track["x_ground"].to_numpy()
        ys = track["y_ground"].to_numpy()
        frames = track["frame"].to_numpy()

        speed, heading, heading_change = kinematics(times, xs, ys)
        dwells = {w: dwell_radius(times, xs, ys, w) for w in dwell_windows_s}

        for i in range(len(frames)):
            r = {
                "frame": int(frames[i]),
                "time": float(times[i]),
                "id": int(tid),
                "class": track["class"][0],
                "x_ground": float(xs[i]),
                "y_ground": float(ys[i]),
                "speed_mps": float(speed[i]),
                "heading_rad": (float(heading[i])
                                if not math.isnan(heading[i]) else None),
                "heading_change_rad": float(heading_change[i]),
                "is_stationary": bool(speed[i] < stationary_speed_mps),
            }
            for w, d in dwells.items():
                r[f"dwell_radius_{int(w)}s"] = float(d[i])
            rows.append(r)

    by_frame: dict[int, list[dict]] = {}
    for r in rows:
        by_frame.setdefault(r["frame"], []).append(r)
    for frame_rows in by_frame.values():
        neighbors_at_frame(frame_rows, neighbor_radius_m)

    return pl.DataFrame(rows, schema_overrides={
        "heading_rad": pl.Float64,
        "nearest_neighbor_id": pl.Int64,
        "nearest_neighbor_dist": pl.Float64,
    })


def summarize_tracks(features: pl.DataFrame, stationary_speed_mps: float) -> list[dict]:
    summary = []
    for tid in sorted(features["id"].unique().to_list()):
        t = features.filter(pl.col("id") == tid)
        speed = t["speed_mps"].to_numpy()
        n_stationary = int((speed < stationary_speed_mps).sum())
        max_neighbors = int(t["n_neighbors_within_radius"].max() or 0)
        dwell5 = t["dwell_radius_5s"].max()
        summary.append({
            "id": int(tid),
            "class": t["class"][0],
            "n_frames": len(t),
            "duration_sec": float(t["time"].max() - t["time"].min()),
            "max_speed_mps": float(speed.max()) if len(speed) else 0.0,
            "mean_speed_mps": float(speed.mean()) if len(speed) else 0.0,
            "median_speed_mps": float(np.median(speed)) if len(speed) else 0.0,
            "stationary_frames": n_stationary,
            "max_dwell_radius_5s": float(dwell5) if dwell5 is not None else 0.0,
            "max_neighbors_within_radius": max_neighbors,
        })
    return summary


def main(args: argparse.Namespace) -> int:
    stem = args.video_stem
    traj_path = Path("data/tracks") / stem / "trajectories.parquet"
    if not traj_path.exists():
        print(f"trajectories not found: {traj_path}", file=sys.stderr)
        print("  run stage 3 first: python 03_build_tracks.py --video-stem "
              f"{stem}", file=sys.stderr)
        return 1

    traj = pl.read_parquet(traj_path)
    print(f"loaded {len(traj)} trajectory rows across "
          f"{traj['id'].n_unique()} tracks")

    try:
        features = compute_features(
            traj,
            dwell_windows_s=args.dwell_windows,
            stationary_speed_mps=args.stationary_speed,
            neighbor_radius_m=args.neighbor_radius,
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    out_path = Path("data/tracks") / stem / "features.parquet"
    features.write_parquet(out_path)
    print(f"wrote {out_path} ({len(features)} rows)")

    summary = summarize_tracks(features, args.stationary_speed)
    summary_path = out_path.with_name("track_features_summary.json")
    summary_path.write_text(json.dumps({
        "params": {
            "dwell_windows_s": args.dwell_windows,
            "stationary_speed_mps": args.stationary_speed,
            "neighbor_radius_m": args.neighbor_radius,
        },
        "tracks": summary,
    }, indent=2))
    print(f"wrote {summary_path}")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video-stem", required=True,
                   help="shared identifier for this clip")
    p.add_argument("--dwell-windows", type=float, nargs="+", default=[2.0, 5.0],
                   help="dwell radius window sizes in seconds (default: 2 5)")
    p.add_argument("--stationary-speed", type=float, default=0.3,
                   help="speed threshold (m/s) below which is_stationary is True (default: 0.3)")
    p.add_argument("--neighbor-radius", type=float, default=2.0,
                   help="radius (m) for n_neighbors_within_radius (default: 2.0)")
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(main(parse_args()) or 0)
