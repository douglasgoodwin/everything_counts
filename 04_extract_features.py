"""Stage 4: feature extraction.

Computes per-frame, per-track features over the trajectory table — the basis
for Whyte-style behavior rules in stage 5.

Feature families implemented in this stage:
  - Kinematics: speed (m/s), heading (rad), heading_change (rad)
  - Persistence: dwell radius over short and long windows; is_stationary flag
  - Social: nearest_neighbor_id and distance; count of neighbors within a radius
  - Context: which scene polygon the sample sits in (zone) and metric distance
    to the nearest market_stall edge (dist_to_stall_m). Both are null when the
    scene has no polygons.json. Zone membership is tested in image space
    (x_img/y_img) since polygons are stored in image pixels; stall distance is
    measured on the ground plane after projecting the stall polygons via the
    homography.

Inputs:
  --video-stem NAME
  data/tracks/<stem>/trajectories.parquet     (required; requires non-null x_ground)
  data/scene/<stem>/polygons.json             (optional; enables zone + stall distance)
  data/scene/<stem>/homography.json           (optional; enables stall distance)

Outputs:
  data/tracks/<stem>/features.parquet
      columns: frame, time, id, class, x_ground, y_ground,
               speed_mps, heading_rad, heading_change_rad,
               dwell_radius_2s, dwell_radius_5s,
               nearest_neighbor_id, nearest_neighbor_dist,
               n_neighbors_within_radius, is_stationary,
               zone, dist_to_stall_m
  data/tracks/<stem>/track_features_summary.json
      per-track aggregates: speed stats, dwell stats, social stats, context
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl


# Overlap priority when a sample falls inside more than one polygon. Principle:
# circulation/specific zones where a person actually walks or stands (entry,
# aisle, sidewalk, ...) outrank the larger structure/context zones they may sit
# beside (market_stall, building_edge, roadway, ...). Covers both the market and
# playground vocabularies; labels not listed fall back to file order.
ZONE_PRIORITY = [
    "entry", "aisle", "sidewalk", "crosswalk", "path", "sitting_edge",
    "play_feature", "market_stall", "building_edge", "play_surface",
    "perimeter", "parking_lane", "roadway", "curb_edge", "tree_occlusion",
]


def load_zone_polygons(stem: str) -> list[dict]:
    """Load all scene polygons as {label, verts(np.ndarray)} in image pixels."""
    path = Path("data/scene") / stem / "polygons.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    return [{"label": p["label"], "verts": np.asarray(p["vertices"], dtype=np.float64)}
            for p in data.get("polygons", [])]


def load_homography(stem: str) -> np.ndarray | None:
    path = Path("data/scene") / stem / "homography.json"
    if not path.exists():
        return None
    return np.array(json.loads(path.read_text())["homography"], dtype=np.float64)


def point_in_poly(x: float, y: float, poly: np.ndarray) -> bool:
    """Scalar ray-casting point-in-polygon test."""
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def assign_zone(x: float, y: float, polygons: list[dict]) -> str | None:
    """Label of the polygon containing (x, y) in image space, by ZONE_PRIORITY."""
    hits = [p["label"] for p in polygons if point_in_poly(x, y, p["verts"])]
    if not hits:
        return None
    for lab in ZONE_PRIORITY:
        if lab in hits:
            return lab
    return hits[0]


def project_polygons_to_ground(polys: list[np.ndarray], H: np.ndarray) -> list[np.ndarray]:
    """Project image-space polygon vertex arrays to the metric ground plane."""
    out = []
    for v in polys:
        h = np.hstack([v, np.ones((len(v), 1))])
        g = (H @ h.T).T
        out.append(g[:, :2] / g[:, 2:3])
    return out


def dist_point_to_polygon(px: float, py: float, poly: np.ndarray) -> float:
    """Minimum distance from a point to a polygon's edge segments (same units)."""
    n = len(poly)
    best = math.inf
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
        cx, cy = ax + t * dx, ay + t * dy
        best = min(best, math.hypot(px - cx, py - cy))
    return best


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
                     neighbor_radius_m: float,
                     polygons: list[dict] | None = None,
                     H: np.ndarray | None = None) -> pl.DataFrame:
    """Compute per-frame, per-track features over the trajectory table.

    If `polygons` is given, each sample gets a `zone` label (image space). If a
    homography `H` is also given and the scene has market_stall polygons, each
    sample also gets `dist_to_stall_m` (0 inside a stall, else metric distance
    to the nearest stall edge on the ground plane).
    """
    if traj["x_ground"].null_count() == len(traj):
        raise ValueError("x_ground/y_ground are all null; stage 4 needs homography from stage 1")

    polygons = polygons or []
    stall_img = [p["verts"] for p in polygons if p["label"] == "market_stall"]
    stall_ground = (project_polygons_to_ground(stall_img, H)
                    if (stall_img and H is not None) else [])

    rows: list[dict] = []
    for tid in sorted(traj["id"].unique().to_list()):
        track = traj.filter(pl.col("id") == tid).sort("frame")
        times = track["time"].to_numpy()
        xs = track["x_ground"].to_numpy()
        ys = track["y_ground"].to_numpy()
        xs_img = track["x_img"].to_numpy()
        ys_img = track["y_img"].to_numpy()
        frames = track["frame"].to_numpy()

        speed, heading, heading_change = kinematics(times, xs, ys)
        dwells = {w: dwell_radius(times, xs, ys, w) for w in dwell_windows_s}

        for i in range(len(frames)):
            zone = assign_zone(xs_img[i], ys_img[i], polygons) if polygons else None
            if stall_ground:
                in_stall = any(point_in_poly(xs_img[i], ys_img[i], v) for v in stall_img)
                dist_stall = (0.0 if in_stall
                              else min(dist_point_to_polygon(xs[i], ys[i], g)
                                       for g in stall_ground))
            else:
                dist_stall = None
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
                "zone": zone,
                "dist_to_stall_m": dist_stall,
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
        "zone": pl.Utf8,
        "dist_to_stall_m": pl.Float64,
    })


def summarize_tracks(features: pl.DataFrame, stationary_speed_mps: float) -> list[dict]:
    summary = []
    for tid in sorted(features["id"].unique().to_list()):
        t = features.filter(pl.col("id") == tid)
        speed = t["speed_mps"].to_numpy()
        n_stationary = int((speed < stationary_speed_mps).sum())
        max_neighbors = int(t["n_neighbors_within_radius"].max() or 0)
        dwell5 = t["dwell_radius_5s"].max()
        zones = [z for z in t["zone"].to_list() if z is not None]
        dominant_zone = max(set(zones), key=zones.count) if zones else None
        dists = [d for d in t["dist_to_stall_m"].to_list() if d is not None]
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
            "dominant_zone": dominant_zone,
            "min_dist_to_stall_m": float(min(dists)) if dists else None,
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

    polygons = load_zone_polygons(stem)
    H = load_homography(stem)
    if polygons:
        labels = sorted({p["label"] for p in polygons})
        print(f"  loaded {len(polygons)} polygon(s) for zone features: {labels}")
        if not any(p["label"] == "market_stall" for p in polygons) or H is None:
            print("  (no market_stall polygons or no homography; dist_to_stall_m left null)")
    else:
        print("  no polygons.json; zone/dist_to_stall_m left null")

    try:
        features = compute_features(
            traj,
            dwell_windows_s=args.dwell_windows,
            stationary_speed_mps=args.stationary_speed,
            neighbor_radius_m=args.neighbor_radius,
            polygons=polygons,
            H=H,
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
