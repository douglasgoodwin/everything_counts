"""Stage 7: behavior atlas.

Builds plan-view (ground-plane) maps and summary tables from one or more
processed clips:
  - dwell intensity heatmap
  - conversation node map
  - storefront attractor map
  - pedestrian/vehicle conflict zone map
  - aggregated counts by class, behavior, time-of-day

Atlases are static images / PDFs, useful both as analysis artifacts and as
reference layers when editing the art film.

Inputs:
  --video-stems NAME [NAME ...]   one or more processed clips
  data/scene/<stem>/...
  data/tracks/<stem>/trajectories.parquet
  data/behaviors/<stem>/segments.parquet

Outputs:
  renders/atlas/<run_id>/*.png
  renders/atlas/<run_id>/summary.parquet
"""

import argparse
import sys


def main(args: argparse.Namespace) -> int:
    raise NotImplementedError("stage 7 (atlas) not implemented yet")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video-stems", nargs="+", required=True, help="one or more clip stems")
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(main(parse_args()) or 0)
