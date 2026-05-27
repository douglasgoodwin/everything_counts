"""Top-down trajectory plot in ground-plane coordinates.

Reads data/tracks/<stem>/trajectories.parquet and writes a PNG showing each
track's path in metric (x_ground, y_ground) space. Overlays the calibration
quad from data/scene/<stem>/homography.json so you can see which tracks fall
inside vs. outside the calibrated zone.

Usage:
  python visualize_ground.py --video-stem kidsyard
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import polars as pl


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video-stem", required=True)
    p.add_argument("--out", default=None,
                   help="output PNG path (default: renders/<stem>_ground.png)")
    p.add_argument("--observed-only", action="store_true",
                   help="hide interpolated (inferred=True) frames")
    args = p.parse_args()

    stem = args.video_stem
    traj_path = Path("data/tracks") / stem / "trajectories.parquet"
    if not traj_path.exists():
        print(f"not found: {traj_path}", file=sys.stderr)
        return 1

    df = pl.read_parquet(traj_path)
    if df["x_ground"].null_count() == len(df):
        print("no ground-plane coords in trajectories; run stage 1 homography first",
              file=sys.stderr)
        return 1

    out = Path(args.out) if args.out else Path("renders") / f"{stem}_ground.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    track_ids = sorted(df["id"].unique().to_list())
    cmap = cm.get_cmap("tab20", max(20, len(track_ids)))

    fig, ax = plt.subplots(figsize=(12, 8))

    # calibration quad (if homography file exists)
    homog_path = Path("data/scene") / stem / "homography.json"
    if homog_path.exists():
        h = json.loads(homog_path.read_text())
        pts = np.array(h["points_world"])
        if len(pts) >= 3:
            # close the polygon
            closed = np.vstack([pts, pts[0]])
            ax.plot(closed[:, 0], closed[:, 1], "k--", linewidth=1.2,
                    alpha=0.4, label="calibration zone")
            ax.scatter(pts[:, 0], pts[:, 1], color="black", s=40,
                       zorder=4, marker="x")

    for i, tid in enumerate(track_ids):
        t = df.filter(pl.col("id") == tid).sort("frame")
        if args.observed_only:
            t = t.filter(pl.col("visible"))
        if len(t) < 2:
            continue
        xg = t["x_ground"].to_numpy()
        yg = t["y_ground"].to_numpy()
        color = cmap(i % cmap.N)
        ax.plot(xg, yg, "-", color=color, linewidth=1.5, alpha=0.85)
        ax.plot(xg[0], yg[0], "o", color=color, markersize=6,
                markeredgecolor="black", markeredgewidth=0.6, zorder=3)
        # label at start
        ax.annotate(str(tid), (xg[0], yg[0]),
                    textcoords="offset points", xytext=(5, 5),
                    fontsize=7, color="black")

    ax.set_xlabel("x_ground (m)")
    ax.set_ylabel("y_ground (m)")
    ax.set_title(f"{stem}: top-down trajectories"
                 + ("  (observed only)" if args.observed_only else ""))
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.invert_yaxis()  # back of scene (y small) at top, foreground at bottom

    plt.tight_layout()
    plt.savefig(str(out), dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
