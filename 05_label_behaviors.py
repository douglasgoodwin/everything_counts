"""Stage 5: Whyte-style behavior labeling.

Applies explicit, inspectable rules to feature segments and emits both a
hard label and a soft score so renderings can show ambiguity rather than
forcing every moment into a single class.

Initial label set:
  - linger / stand       low speed, small radius, 5-60s, near edge/storefront
  - sit_candidate        very low speed, longer duration, near sittable edge
  - conversation         2-4 people mutually close, low speed, >10-20s
  - storefront_attractor repeated stops near a storefront polygon
  - triangulation        repeated clustering around the same feature/event
  - pure_flow            uninterrupted traversal through a corridor
  - vehicle_conflict     pedestrian/vehicle proximity event in shared zone

Inputs:
  --video-stem NAME
  data/tracks/<stem>/features.parquet
  data/tracks/<stem>/trajectories.parquet

Outputs:
  data/behaviors/<video_stem>/segments.parquet
      columns: id, class, start_frame, end_frame, behavior_label,
               behavior_score, rationale
"""

import argparse
import sys


def main(args: argparse.Namespace) -> int:
    raise NotImplementedError("stage 5 (behavior labeling) not implemented yet")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video-stem", required=True, help="shared identifier for this clip")
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(main(parse_args()) or 0)
