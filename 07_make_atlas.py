"""Stage 7: behavior atlas.

Builds plan-view (ground-plane) maps and a cross-stem summary table from one
or more processed clips. Each scene has its own ground-plane coordinate
system (from its own homography), so figures are produced per-stem; only the
summary table aggregates across clips.

Inputs (per stem):
  data/tracks/<stem>/trajectories.parquet   (required)
  data/behaviors/<stem>/segments.parquet    (optional; if present, overlaid)
  data/scene/<stem>/homography.json         (optional; calibration polygon)

Outputs:
  renders/atlas/<run_id>/<stem>_behavior.png   trajectories + segment overlays
  renders/atlas/<run_id>/<stem>_density.png    2D histogram of anchor positions
  renders/atlas/<run_id>/summary.parquet       one row per stem
  renders/atlas/<run_id>/summary.json          same, plus run metadata

Usage:
  python 07_make_atlas.py --video-stems kidsyard
  python 07_make_atlas.py --video-stems kidsyard older_kids market \
                          --run-id 2026-05-week3
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl


# matplotlib hex colors (#RRGGBB) matching stage 6's BGR palette
LINGER_HEX = "#F5A528"
CONVERSATION_HEX = "#FFDC28"
FLOW_HEX = "#50C8D0"
TRAJ_HEX = "#5060A0"


def load_stem(stem: str):
    """Load (trajectories, segments_or_None, homog_or_None) for a stem.

    Raises FileNotFoundError if trajectories are missing.
    """
    traj_path = Path("data/tracks") / stem / "trajectories.parquet"
    if not traj_path.exists():
        raise FileNotFoundError(f"missing {traj_path}")
    traj = pl.read_parquet(traj_path)
    if traj["x_ground"].null_count() == len(traj):
        raise ValueError(f"{traj_path} has all-null ground coords; "
                         f"run stage 1 homography for {stem}")

    seg_path = Path("data/behaviors") / stem / "segments.parquet"
    seg = pl.read_parquet(seg_path) if seg_path.exists() else None

    homog_path = Path("data/scene") / stem / "homography.json"
    homog = json.loads(homog_path.read_text()) if homog_path.exists() else None

    return traj, seg, homog


def _draw_calibration(ax, homog):
    if homog is None:
        return
    pts = np.array(homog.get("points_world", []))
    if len(pts) < 3:
        return
    closed = np.vstack([pts, pts[0]])
    ax.plot(closed[:, 0], closed[:, 1], "k--", linewidth=1.0, alpha=0.4)
    ax.scatter(pts[:, 0], pts[:, 1], color="black", s=30, marker="x", zorder=4)


def _draw_trajectories(ax, traj):
    for tid in traj["id"].unique().to_list():
        t = traj.filter(pl.col("id") == tid).sort("frame")
        if len(t) < 2:
            continue
        ax.plot(t["x_ground"].to_numpy(), t["y_ground"].to_numpy(),
                "-", color=TRAJ_HEX, alpha=0.35, linewidth=0.8)


def _draw_linger_nodes(ax, traj, seg):
    for r in seg.filter(pl.col("behavior_label") == "linger").iter_rows(named=True):
        tid = r["primary_id"]
        slice_ = traj.filter(
            (pl.col("id") == tid)
            & (pl.col("frame") >= r["start_frame"])
            & (pl.col("frame") <= r["end_frame"])
        )
        if len(slice_) == 0:
            continue
        cx = float(slice_["x_ground"].mean())
        cy = float(slice_["y_ground"].mean())
        # marker size scales with duration in seconds
        size = 120 + 30 * float(r["duration_sec"])
        ax.scatter([cx], [cy], s=size, c=LINGER_HEX, alpha=0.55,
                   edgecolors=LINGER_HEX, linewidths=1.0, zorder=4)


def _draw_conversation_links(ax, traj, seg):
    for r in seg.filter(pl.col("behavior_label") == "conversation").iter_rows(named=True):
        participants = list(r["participant_ids"])
        mid = (r["start_frame"] + r["end_frame"]) // 2
        pts = []
        for pid in participants:
            p = traj.filter((pl.col("id") == pid) & (pl.col("frame") == mid))
            if len(p) > 0:
                pts.append((float(p["x_ground"][0]), float(p["y_ground"][0])))
        if len(pts) < 2:
            continue
        ax.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]],
                "-", color=CONVERSATION_HEX, linewidth=2.0, alpha=0.85, zorder=3)
        for x, y in pts:
            ax.scatter([x], [y], s=60, c=CONVERSATION_HEX,
                       edgecolors="black", linewidths=0.5, zorder=4)


def _draw_flow_paths(ax, traj, seg):
    for r in seg.filter(pl.col("behavior_label") == "pure_flow").iter_rows(named=True):
        tid = r["primary_id"]
        path = traj.filter(
            (pl.col("id") == tid)
            & (pl.col("frame") >= r["start_frame"])
            & (pl.col("frame") <= r["end_frame"])
        ).sort("frame")
        if len(path) < 2:
            continue
        xs = path["x_ground"].to_numpy()
        ys = path["y_ground"].to_numpy()
        ax.plot(xs, ys, "-", color=FLOW_HEX, alpha=0.85, linewidth=2.0, zorder=3)
        ax.annotate("", xy=(xs[-1], ys[-1]), xytext=(xs[-2], ys[-2]),
                    arrowprops=dict(arrowstyle="->", color=FLOW_HEX, lw=2),
                    zorder=3)


def draw_behavior_atlas(stem: str, traj: pl.DataFrame, seg: pl.DataFrame | None,
                         homog: dict | None, out: Path):
    fig, ax = plt.subplots(figsize=(12, 8))
    _draw_calibration(ax, homog)
    _draw_trajectories(ax, traj)
    if seg is not None and len(seg) > 0:
        _draw_flow_paths(ax, traj, seg)
        _draw_conversation_links(ax, traj, seg)
        _draw_linger_nodes(ax, traj, seg)
    ax.set_xlabel("x_ground (m)")
    ax.set_ylabel("y_ground (m)")
    ax.set_title(f"{stem}: behavior atlas")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(str(out), dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def draw_density_map(stem: str, traj: pl.DataFrame, homog: dict | None,
                     out: Path, bins: int = 40):
    fig, ax = plt.subplots(figsize=(12, 8))
    xs = traj["x_ground"].to_numpy()
    ys = traj["y_ground"].to_numpy()
    h, xe, ye, im = ax.hist2d(xs, ys, bins=bins, cmap="inferno", cmin=0.5)
    plt.colorbar(im, ax=ax, label="trajectory samples per bin")
    _draw_calibration(ax, homog)
    ax.set_xlabel("x_ground (m)")
    ax.set_ylabel("y_ground (m)")
    ax.set_title(f"{stem}: trajectory density")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.2)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(str(out), dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def compute_stem_summary(stem: str, traj: pl.DataFrame,
                          seg: pl.DataFrame | None) -> dict:
    row: dict = {
        "stem": stem,
        "n_tracks": int(traj["id"].n_unique()),
        "n_trajectory_rows": int(len(traj)),
        "duration_sec": (float(traj["time"].max() - traj["time"].min())
                          if len(traj) > 0 else 0.0),
        "n_segments": int(len(seg)) if seg is not None else 0,
        "n_linger": 0, "n_conversation": 0, "n_pure_flow": 0,
        "linger_total_sec": 0.0, "conversation_total_sec": 0.0,
        "pure_flow_total_sec": 0.0,
    }
    if seg is not None and len(seg) > 0:
        for label in ("linger", "conversation", "pure_flow"):
            sub = seg.filter(pl.col("behavior_label") == label)
            row[f"n_{label}"] = int(len(sub))
            row[f"{label}_total_sec"] = float(sub["duration_sec"].sum() or 0.0)
    return row


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video-stems", nargs="+", required=True,
                   help="one or more clip stems to atlas")
    p.add_argument("--run-id", default=None,
                   help="output subdirectory under renders/atlas/ "
                        "(default: ISO timestamp)")
    args = p.parse_args()

    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("renders/atlas") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict] = []
    for stem in args.video_stems:
        try:
            traj, seg, homog = load_stem(stem)
        except (FileNotFoundError, ValueError) as e:
            print(f"skipping {stem}: {e}", file=sys.stderr)
            continue
        draw_behavior_atlas(stem, traj, seg, homog,
                            out_dir / f"{stem}_behavior.png")
        draw_density_map(stem, traj, homog,
                         out_dir / f"{stem}_density.png")
        summaries.append(compute_stem_summary(stem, traj, seg))

    if not summaries:
        print("no stems produced output; aborting", file=sys.stderr)
        return 1

    summary_df = pl.DataFrame(summaries)
    summary_path = out_dir / "summary.parquet"
    summary_df.write_parquet(summary_path)
    print(f"wrote {summary_path}")

    summary_json_path = out_dir / "summary.json"
    summary_json_path.write_text(json.dumps({
        "run_id": run_id,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stems": [s["stem"] for s in summaries],
        "per_stem": summaries,
    }, indent=2))
    print(f"wrote {summary_json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
