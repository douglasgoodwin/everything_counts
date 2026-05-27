"""Stage 5: rule-based behavior labeling.

Reads per-frame features and emits behavior segments — contiguous spans where
a track (or a pair of tracks) was doing a recognizable thing. The rules are
explicit and inspectable; each segment carries a rationale string so you can
audit *why* it fired.

Implemented rules (polygon-independent — work without polygons.json):
  - linger      a track stays in a small dwell radius for >= N seconds
  - pure_flow   a track moves fast and straight for >= N seconds
  - conversation  two tracks both stationary AND within R meters for >= N seconds

Polygon-dependent rules (sit_candidate, play_feature_attractor, triangulation)
are intentionally not implemented here; they'll be added once polygons.json
is populated for the relevant scenes.

Inputs:
  --video-stem NAME
  data/tracks/<stem>/features.parquet

Outputs:
  data/behaviors/<video_stem>/segments.parquet
      columns: behavior_label, start_frame, end_frame, start_time, end_time,
               duration_sec, primary_id, participant_ids (list[int]), class,
               behavior_score, rationale
  data/behaviors/<video_stem>/segments_summary.json
      counts per label + params used
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl


def find_runs(cond: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous True runs in `cond`. Returns list of (start_idx, end_idx) inclusive."""
    runs = []
    n = len(cond)
    i = 0
    while i < n:
        if not cond[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and cond[j + 1]:
            j += 1
        runs.append((i, j))
        i = j + 1
    return runs


def find_runs_with_gaps(cond: np.ndarray, frames: list[int],
                        max_gap_frames: int) -> list[tuple[int, int]]:
    """Like find_runs, but breaks a run when the frame index jumps by more
    than max_gap_frames between consecutive True positions.
    """
    runs = []
    n = len(cond)
    i = 0
    while i < n:
        if not cond[i]:
            i += 1
            continue
        j = i
        while (j + 1 < n
               and cond[j + 1]
               and (frames[j + 1] - frames[j]) <= max_gap_frames):
            j += 1
        runs.append((i, j))
        i = j + 1
    return runs


def detect_linger(track_feat: pl.DataFrame, *,
                  max_dwell_radius_m: float,
                  min_duration_s: float) -> list[dict]:
    """Per-track: contiguous frames where dwell_radius_5s stays within
    max_dwell_radius_m, for at least min_duration_s. Uses the 5-second
    rolling dwell radius rather than the per-frame is_stationary binary,
    which flickers from mask jitter.
    """
    frames = track_feat["frame"].to_numpy()
    times = track_feat["time"].to_numpy()
    dwell = track_feat["dwell_radius_5s"].to_numpy()
    track_id = int(track_feat["id"][0])
    cls = track_feat["class"][0]

    cond = dwell <= max_dwell_radius_m
    runs = find_runs_with_gaps(cond, frames.tolist(), max_gap_frames=4)

    segments = []
    for s, e in runs:
        duration = float(times[e] - times[s])
        if duration < min_duration_s:
            continue
        max_radius = float(dwell[s:e + 1].max())
        segments.append({
            "behavior_label": "linger",
            "start_frame": int(frames[s]),
            "end_frame": int(frames[e]),
            "start_time": float(times[s]),
            "end_time": float(times[e]),
            "duration_sec": duration,
            "primary_id": track_id,
            "participant_ids": [track_id],
            "class": cls,
            "behavior_score": float(min(1.0, duration / min_duration_s)),
            "rationale": (f"id={track_id} stationary, max dwell radius "
                          f"{max_radius:.1f}m, for {duration:.1f}s"),
        })
    return segments


def detect_pure_flow(track_feat: pl.DataFrame, *,
                     min_speed_mps: float,
                     min_duration_s: float,
                     max_total_heading_change_deg: float) -> list[dict]:
    """Per-track: contiguous frames where speed >= min_speed_mps AND the
    cumulative |heading_change| over the span stays below
    max_total_heading_change_deg (i.e., the track is going somewhere, not
    pacing or circling).
    """
    frames = track_feat["frame"].to_numpy()
    times = track_feat["time"].to_numpy()
    speed = track_feat["speed_mps"].to_numpy()
    heading_change = track_feat["heading_change_rad"].to_numpy()
    track_id = int(track_feat["id"][0])
    cls = track_feat["class"][0]

    cond = speed >= min_speed_mps
    runs = find_runs_with_gaps(cond, frames.tolist(), max_gap_frames=4)

    max_total_hc_rad = math.radians(max_total_heading_change_deg)
    segments = []
    for s, e in runs:
        duration = float(times[e] - times[s])
        if duration < min_duration_s:
            continue
        # heading_change is per-step diff; sum of absolute values across the run
        # excluding the first sample of the run (which references "before the run")
        total_hc = float(np.abs(heading_change[s + 1:e + 1]).sum()) if e > s else 0.0
        if total_hc > max_total_hc_rad:
            continue
        mean_speed = float(speed[s:e + 1].mean())
        segments.append({
            "behavior_label": "pure_flow",
            "start_frame": int(frames[s]),
            "end_frame": int(frames[e]),
            "start_time": float(times[s]),
            "end_time": float(times[e]),
            "duration_sec": duration,
            "primary_id": track_id,
            "participant_ids": [track_id],
            "class": cls,
            "behavior_score": float(min(1.0, duration / (2 * min_duration_s))),
            "rationale": (f"id={track_id} speed {mean_speed:.1f}m/s avg, "
                          f"heading dev {math.degrees(total_hc):.0f}deg, "
                          f"for {duration:.1f}s"),
        })
    return segments


def detect_pair_conversation(track_a: pl.DataFrame, track_b: pl.DataFrame, *,
                             radius_m: float, min_duration_s: float,
                             max_dwell_radius_m: float,
                             max_gap_frames: int = 4) -> list[dict]:
    """Two tracks both with dwell_radius_5s <= max_dwell_radius_m AND within
    radius_m of each other for a contiguous span of at least min_duration_s.
    """
    a_lookup = {int(r["frame"]): r for r in track_a.iter_rows(named=True)}
    b_lookup = {int(r["frame"]): r for r in track_b.iter_rows(named=True)}
    overlap = sorted(set(a_lookup) & set(b_lookup))
    if not overlap:
        return []

    cond = np.zeros(len(overlap), dtype=bool)
    distances = np.zeros(len(overlap))
    times = np.zeros(len(overlap))
    for k, f in enumerate(overlap):
        ra = a_lookup[f]
        rb = b_lookup[f]
        d = math.hypot(ra["x_ground"] - rb["x_ground"],
                       ra["y_ground"] - rb["y_ground"])
        distances[k] = d
        times[k] = ra["time"]
        cond[k] = (d <= radius_m
                   and ra["dwell_radius_5s"] <= max_dwell_radius_m
                   and rb["dwell_radius_5s"] <= max_dwell_radius_m)

    runs = find_runs_with_gaps(cond, overlap, max_gap_frames=max_gap_frames)

    id_a = int(track_a["id"][0])
    id_b = int(track_b["id"][0])
    cls = track_a["class"][0]
    segments = []
    for s, e in runs:
        duration = float(times[e] - times[s])
        if duration < min_duration_s:
            continue
        mean_d = float(distances[s:e + 1].mean())
        segments.append({
            "behavior_label": "conversation",
            "start_frame": overlap[s],
            "end_frame": overlap[e],
            "start_time": float(times[s]),
            "end_time": float(times[e]),
            "duration_sec": duration,
            "primary_id": min(id_a, id_b),
            "participant_ids": sorted([id_a, id_b]),
            "class": cls,
            "behavior_score": float(min(1.0, duration / min_duration_s)),
            "rationale": (f"ids {id_a},{id_b} within {mean_d:.1f}m, "
                          f"both stationary, for {duration:.1f}s"),
        })
    return segments


def label_behaviors(features: pl.DataFrame, *,
                    linger_max_dwell_m: float,
                    linger_min_sec: float,
                    flow_min_speed_mps: float,
                    flow_min_sec: float,
                    flow_max_heading_change_deg: float,
                    conversation_radius_m: float,
                    conversation_min_sec: float,
                    conversation_max_dwell_m: float) -> list[dict]:
    feat_by_track = {
        int(tid): features.filter(pl.col("id") == tid).sort("frame")
        for tid in sorted(features["id"].unique().to_list())
    }
    segments: list[dict] = []

    for track in feat_by_track.values():
        segments.extend(detect_linger(
            track,
            max_dwell_radius_m=linger_max_dwell_m,
            min_duration_s=linger_min_sec,
        ))
        segments.extend(detect_pure_flow(
            track,
            min_speed_mps=flow_min_speed_mps,
            min_duration_s=flow_min_sec,
            max_total_heading_change_deg=flow_max_heading_change_deg,
        ))

    track_ids = sorted(feat_by_track)
    for i, id_a in enumerate(track_ids):
        for id_b in track_ids[i + 1:]:
            segments.extend(detect_pair_conversation(
                feat_by_track[id_a], feat_by_track[id_b],
                radius_m=conversation_radius_m,
                min_duration_s=conversation_min_sec,
                max_dwell_radius_m=conversation_max_dwell_m,
            ))

    return segments


def main(args: argparse.Namespace) -> int:
    stem = args.video_stem
    feat_path = Path("data/tracks") / stem / "features.parquet"
    if not feat_path.exists():
        print(f"features not found: {feat_path}", file=sys.stderr)
        print(f"  run stage 4 first: python 04_extract_features.py --video-stem "
              f"{stem}", file=sys.stderr)
        return 1

    features = pl.read_parquet(feat_path)
    print(f"loaded {len(features)} feature rows across "
          f"{features['id'].n_unique()} tracks")

    segments = label_behaviors(
        features,
        linger_max_dwell_m=args.linger_max_dwell,
        linger_min_sec=args.linger_min_sec,
        flow_min_speed_mps=args.flow_min_speed,
        flow_min_sec=args.flow_min_sec,
        flow_max_heading_change_deg=args.flow_max_heading_change,
        conversation_radius_m=args.conversation_radius,
        conversation_min_sec=args.conversation_min_sec,
        conversation_max_dwell_m=args.conversation_max_dwell,
    )

    out_dir = Path("data/behaviors") / stem
    out_dir.mkdir(parents=True, exist_ok=True)

    if segments:
        df = pl.DataFrame(segments, schema_overrides={
            "participant_ids": pl.List(pl.Int64),
        })
    else:
        df = pl.DataFrame(schema={
            "behavior_label": pl.Utf8, "start_frame": pl.Int64,
            "end_frame": pl.Int64, "start_time": pl.Float64,
            "end_time": pl.Float64, "duration_sec": pl.Float64,
            "primary_id": pl.Int64, "participant_ids": pl.List(pl.Int64),
            "class": pl.Utf8, "behavior_score": pl.Float64, "rationale": pl.Utf8,
        })
    out_path = out_dir / "segments.parquet"
    df.write_parquet(out_path)
    print(f"wrote {out_path} ({len(df)} segments)")

    by_label: dict[str, int] = {}
    for s in segments:
        by_label[s["behavior_label"]] = by_label.get(s["behavior_label"], 0) + 1

    summary = {
        "params": {
            "linger_max_dwell_m": args.linger_max_dwell,
            "linger_min_sec": args.linger_min_sec,
            "flow_min_speed_mps": args.flow_min_speed,
            "flow_min_sec": args.flow_min_sec,
            "flow_max_heading_change_deg": args.flow_max_heading_change,
            "conversation_radius_m": args.conversation_radius,
            "conversation_min_sec": args.conversation_min_sec,
            "conversation_max_dwell_m": args.conversation_max_dwell,
        },
        "counts_by_label": by_label,
        "total_segments": len(segments),
    }
    summary_path = out_dir / "segments_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"wrote {summary_path}  ({by_label})")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video-stem", required=True,
                   help="shared identifier for this clip")
    # linger thresholds
    p.add_argument("--linger-max-dwell", type=float, default=2.5,
                   help="max dwell_radius_5s (m) to count as lingering (default: 2.5)")
    p.add_argument("--linger-min-sec", type=float, default=4.0,
                   help="minimum linger duration in seconds (default: 4.0)")
    # pure_flow thresholds
    p.add_argument("--flow-min-speed", type=float, default=3.0,
                   help="min speed (m/s) to qualify as flow (default: 3.0)")
    p.add_argument("--flow-min-sec", type=float, default=2.0,
                   help="minimum flow duration in seconds (default: 2.0)")
    p.add_argument("--flow-max-heading-change", type=float, default=180.0,
                   help="max cumulative |heading change| over a flow span in degrees (default: 180)")
    # conversation thresholds
    p.add_argument("--conversation-radius", type=float, default=3.0,
                   help="max pairwise distance (m) for a conversation (default: 3.0)")
    p.add_argument("--conversation-min-sec", type=float, default=5.0,
                   help="minimum conversation duration in seconds (default: 5.0)")
    p.add_argument("--conversation-max-dwell", type=float, default=2.5,
                   help="max dwell_radius_5s (m) for both tracks in a conversation (default: 2.5)")
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(main(parse_args()) or 0)
