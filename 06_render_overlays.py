"""Stage 6: video overlay rendering.

Produces two films from the same tracks and behavior segments:

  1. Debug film: original video with masks, IDs, anchors, visibility states,
     and inferred-vs-observed markers. Used to validate model output and
     geometry.

  2. Art film overlay: fading traces, silhouette ghosts, and Whyte-style
     symbolic overlays:
       - thin lines for flow
       - glowing nodes for linger
       - paired dotted halos for conversation
       - storefront glyphs / warmer color for storefront attraction
       - interruptions where tree occlusion is strongest

Inputs:
  --video-stem NAME
  --mode {debug,art,both}    default: both
  data/video/<stem>.<ext>
  data/scene/<stem>/polygons.json
  data/tracks/<stem>/trajectories.parquet
  data/behaviors/<stem>/segments.parquet

Outputs:
  renders/<video_stem>__debug.mp4
  renders/<video_stem>__art.mp4
"""

import argparse
import sys


def main(args: argparse.Namespace) -> int:
    raise NotImplementedError("stage 6 (overlay rendering) not implemented yet")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--video-stem", required=True, help="shared identifier for this clip")
    p.add_argument("--mode", choices=["debug", "art", "both"], default="both")
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(main(parse_args()) or 0)
