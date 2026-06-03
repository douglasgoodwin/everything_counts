# _EC

Video analysis of people, cars, and trucks captured by a fixed tripod-mounted
camera looking down on a public space. The pipeline produces clean trajectories
and Whyte-style interpretive behavior labels (linger, conversation,
triangulation, storefront attraction, pedestrian/vehicle conflict, pure flow),
and renders both a per-frame overlay film and plan-view summary atlases.

The ML layer is instrumental: a promptable video segmentation model produces
masks and track IDs. Everything downstream — geometry, behavior rules,
rendering — is plain Python so the interpretive layer stays legible.

## Pipeline

| Stage | Script | Status | Produces |
|---|---|---|---|
| 1 | `01_calibrate_scene.py` | implemented | Ground-plane homography and static scene polygons |
| 2 | `02_run_vis.py` | implemented | Per-frame masks, bboxes, classes, and track IDs via SAM 3 |
| 3 | `03_build_tracks.py` | implemented | Canonical trajectory table with smoothed anchors projected to ground plane |
| 4 | `04_extract_features.py` | implemented | Per-frame kinematics, dwell, social, and polygon-context features |
| 5 | `05_label_behaviors.py` | implemented | Rule-based behavior segments (linger / pure_flow / conversation) |
| 6 | `06_render_overlays.py` | implemented | Overlay video — face dots (state-colored) or Whyte-style symbolic marks |
| 7 | `07_make_atlas.py` | implemented | Plan-view behavior atlas + trajectory density + cross-clip summary |

Each stage reads from disk and writes to disk. Stages can be re-run
independently as long as their inputs exist.

## Setup

Python 3.12. On Mac, stage 2 runs on MPS (Apple Silicon GPU) with CPU fallback
for ops without an MPS kernel.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### SAM 3 checkpoint

SAM 3 weights live behind a Meta license:

```bash
# 1. accept the license at https://huggingface.co/facebook/sam3
# 2. create a Read-scope access token at https://huggingface.co/settings/tokens
# 3. authenticate (paste the token when prompted)
hf auth login
# 4. download into models/ (gitignored)
hf download facebook/sam3 sam3.pt --local-dir models/
```

## Usage

The pipeline runs per video, keyed by a `<video_stem>` that ties all the
artifacts for one clip together. Every script accepts `--video` or
`--video-stem` to scope its work to one clip.

### Adding a new scene (end to end)

Drop the clip at `data/video/<stem>.mp4`; every artifact is keyed by `<stem>`.
Then walk the stages. Two scene-specific choices: the **prompts** (stage 2) and
the **polygon labelset** (stage 1) — pick the vocabulary that fits the space
(`playground`, `street`, `market`, or add one to `LABEL_SETS`).

```bash
STEM=mynewscene
VIDEO=data/video/$STEM.mp4

# 1. reference frame (pick a frame with clear ground + typical activity)
python 01_calibrate_scene.py frame --video $VIDEO --frame 0

# 1a. homography — Google Earth lat/lon gives true scale (recommended).
#     Click 6-8 ground points spread across the frame; paste each point's
#     Google Earth coordinate when prompted. Watch the reprojection error.
python 01_calibrate_scene.py homography --video $VIDEO --coords latlon

# 1b. polygons — choose the labelset for this scene type
python 01_calibrate_scene.py polygons --video $VIDEO --labelset market

# 2. SMOKE TEST before a long run: confirm SAM 3 finds your subjects + timing
python 02_run_vis.py infer --video $VIDEO --start-sec 0 --end-sec 30 --fps 3 \
    --prompts person car truck
#    inspect data/tracks/$STEM/raw_instances.parquet, then do the full run:
python 02_run_vis.py infer --video $VIDEO --fps 3 --prompts person car truck

# 3-4. trajectories (+ stall filter if market) and features
python 03_build_tracks.py --video-stem $STEM
python 04_extract_features.py --video-stem $STEM

# 5-6. behaviors + a QA render
python 05_label_behaviors.py --video-stem $STEM
python 06_render_overlays.py --video-stem $STEM --style faces --trails
```

Tips learned the hard way:

- **Always smoke-test stage 2** on a short slice first — the full clip can take
  hours (≈0.3 fps with three prompts on an M4 Pro), and you want to catch bad
  prompts or missed subjects before committing.
- **Pick ground-plane points** for the homography (curb corners, paint, drain
  covers) — never rooftops or anything elevated — and spread them out; clustered
  or near-coincident points blow up the far-field error.
- **Polygons are stored in image pixels at native resolution.** For anamorphic
  clips, calibrate and draw at the stored size; aspect is corrected only at the
  stage-6 render. Re-running a stage just needs its inputs on disk.

### Stage 1 — scene calibration

For each source video, extract a still reference frame, define a ground-plane
homography by clicking points, and optionally draw labeled scene polygons.

```bash
# 1. extract a reference frame
python 01_calibrate_scene.py frame --video data/video/kidsyard.mp4 --frame 600

# 2. interactive homography calibration (arbitrary meters)
python 01_calibrate_scene.py homography --video data/video/kidsyard.mp4

# 2b. homography from Google Earth lat/lon instead of guessed meters
python 01_calibrate_scene.py homography --video data/video/lookingeast.mp4 --coords latlon

# 3. (optional) interactive polygon annotation, per-scene label set
python 01_calibrate_scene.py polygons --video data/video/lookingeast.mp4 --labelset market
```

Homography window keys: click ground points, press `w` to type the world
coordinate in the terminal, `u` to undo, `s` to save, `q` to quit. 4 points is
the math minimum; 6–8 spread across the frame is much more stable.

World coordinates can be entered two ways (`--coords`):

- `meters` (default) — arbitrary `(x, y)` in metres with any consistent origin.
- `latlon` — paste each point's Google Earth coordinate, either DMS
  (`48°49'47.64"N 2°22'04.96"E`, lat- or lon-first) or decimal. Points are
  projected to a local east-north metric plane (first point = origin), so the
  homography is true-scale and georeferenced. The saved `homography.json` keeps
  the raw lat/lon, origin, and reprojection error.

Correspondences can also be supplied non-interactively with
`--points file.json` (each point has a `pixel` and a `latlon`/`world`), handy
when the pixels and coordinates are already known.

Polygon vocabularies are per-scene, selected with `--labelset` (defined in
`LABEL_SETS` in `01_calibrate_scene.py`):

- `playground` (default) — `play_surface`, `play_feature`, `path`, `perimeter`, `sitting_edge`, `entry`, `tree_occlusion`
- `street` — `sidewalk`, `roadway`, `crosswalk`, `parking_lane`, `curb_edge`, `building_edge`, `entry`, `tree_occlusion`
- `market` — `market_stall`, `aisle`, `building_edge`, `roadway`, `sidewalk`, `entry`, `perimeter`, `tree_occlusion`

`polygons.json` records the `labelset` used. Polygons are stored in image
pixels; downstream stages test membership in image space and project to ground
only where metric distances are needed.

### Stage 2 — SAM 3 inference

Detect and track concepts across a video (or a temporal slice). MPS-first on
Mac; auto-falls back to CPU for ops without an MPS kernel.

```bash
# smoke test: 5 seconds at 6 fps = 30 frames
python 02_run_vis.py infer \
    --video data/video/kidsyard.mp4 \
    --start-sec 0 --end-sec 5 --fps 6 \
    --prompts person
```

Useful flags:

- `--prompts person car truck` — concept prompts; class index = position in this list
- `--start-sec / --end-sec / --fps` — slice and resample via ffmpeg
- `--device auto|mps|cuda|cpu` — auto picks the fastest available
- `--checkpoint models/sam3.pt`
- `--conf 0.25`, `--imgsz 640`

Frame 0 prints both requested and actual device:

```
device (requested): mps
device (actual): mps:0
```

There's also a benchmark subcommand for timing the same slice across devices:

```bash
python 02_run_vis.py bench --video data/video/kidsyard.mp4 \
    --start-sec 0 --end-sec 2 --fps 6 --devices mps cpu
```

### Stage 3 — track canonicalization

Smooth raw per-frame instances into clean trajectories, interpolate short
occlusion gaps (flagged `inferred`), and project anchors to the ground plane
using stage 1's homography.

```bash
python 03_build_tracks.py --video-stem kidsyard
```

Useful flags:

- `--min-track-length 3` — drop tracks shorter than this many observed frames
- `--max-gap-frames 8` — fill within-track gaps up to this length
- `--smooth-window 5 --smooth-order 2` — Savitzky-Golay smoothing

**Static in-stall vehicle filter.** Promptable segmentation reads snow-covered
market stalls as parked `car`/`truck`. When `polygons.json` has `market_stall`
regions, stage 3 drops vehicle tracks that barely move *and* sit inside a stall
polygon — removing those false positives while sparing real parked cars (which
fall outside the stalls) and moving traffic (large displacement). Controls:
`--no-stall-filter`, `--stall-labels market_stall`, `--stall-classes car truck`,
`--stall-move-thresh 20` (px span), `--stall-inside-frac 0.6`.

If `data/scene/<stem>/homography.json` doesn't exist, the script runs with
`x_ground`/`y_ground` as nulls — stages 4–7 then refuse to run, so produce
the homography first for any clip you want to analyze.

### Stage 4 — feature extraction

```bash
python 04_extract_features.py --video-stem kidsyard
```

Per-frame, per-track features used downstream by stages 5+:

- **Kinematics** — `speed_mps`, `heading_rad`, `heading_change_rad`
- **Persistence** — `dwell_radius_2s`, `dwell_radius_5s`, `is_stationary`
- **Social** — `nearest_neighbor_id`, `nearest_neighbor_dist`, `n_neighbors_within_radius`
- **Context** (when `polygons.json` exists) — `zone` (which polygon the sample
  is in; circulation zones like `aisle`/`sidewalk` outrank structure zones like
  `market_stall` on overlap) and `dist_to_stall_m` (metres to the nearest stall
  edge, 0 inside). Both are null for scenes without polygons.

Tunable: `--stationary-speed`, `--dwell-windows`, `--neighbor-radius`.

### Stage 5 — behavior labels

```bash
python 05_label_behaviors.py --video-stem kidsyard
```

Polygon-independent rules:

- **linger** — `dwell_radius_5s <= max` for ≥ N seconds
- **pure_flow** — `speed_mps >= min` for ≥ N seconds, cumulative heading change bounded
- **conversation** — two tracks both with low dwell + pairwise distance ≤ R for ≥ N seconds

Polygon-dependent rules are not implemented yet. Stage 4 now emits the context
features they need (`zone`, `dist_to_stall_m`), so the market rules (stall
browsing, aisle flow, lingering at a stall) and the playground rules
(`sit_candidate`, `play_feature_attractor`, `triangulation`) are the next
extension for clips that have a `polygons.json`.

Tunable thresholds:

```bash
python 05_label_behaviors.py --video-stem kidsyard \
    --linger-max-dwell 2.5 --linger-min-sec 4 \
    --flow-min-speed 3.0 --flow-min-sec 2 --flow-max-heading-change 180 \
    --conversation-radius 3.0 --conversation-min-sec 5 --conversation-max-dwell 2.5
```

Each segment carries a human-readable `rationale` string so you can audit
why it fired.

### Stage 6 — overlay rendering

Renders an mp4 with one of three styles:

```bash
# face dots colored by state (resting / walking / running)
python 06_render_overlays.py --video-stem kidsyard --style faces --trails

# Whyte-style symbolic overlays: linger glows, conversation halos, pure_flow traces
python 06_render_overlays.py --video-stem kidsyard --style artfilm

# both layers stacked
python 06_render_overlays.py --video-stem kidsyard --style both --trails
```

Each writes `renders/<stem>_<style>.mp4` and a PNG snapshot of the most-active
frame. H.264 encoding via ffmpeg subprocess pipe — OpenCV's `mp4v` fourcc
produces files QuickTime on macOS plays as solid green.

Anamorphic sources (e.g. the 720×480 SAR 32:27 market clip) are processed at
their stored pixel size, but the render is tagged with the source display
aspect ratio (probed via ffprobe) so it plays undistorted — 16:9 rather than a
squished 3:2.

### Stage 7 — atlas

Plan-view (top-down) maps + cross-clip summary table.

```bash
python 07_make_atlas.py --video-stems kidsyard
# multi-clip:
python 07_make_atlas.py --video-stems kidsyard older_kids market --run-id 2026-05
```

Outputs go to `renders/atlas/<run_id>/`:

- `<stem>_behavior.png` — trajectories overlaid with linger nodes, conversation links, and pure_flow paths
- `<stem>_density.png` — 2D histogram of anchor positions, with calibration polygon drawn
- `summary.parquet` / `summary.json` — per-stem counts and aggregated durations

Each scene has its own ground-plane coordinate system, so figures are produced
per-stem rather than overlaid; only the summary aggregates across clips.

### Auxiliary scripts

- `visualize_raw.py` — raw debug view (face dots + optional trails). Roughly equivalent to `06 --style faces`. Kept for inspecting raw stage 2 output without requiring stage 3+.
- `visualize_ground.py` — quick top-down trajectory plot. Simpler than stage 7; useful for sanity-checking homography immediately after stage 3.

## Trajectory table

The core intermediate dataset, written by stage 3 to
`data/tracks/<stem>/trajectories.parquet`:

| frame | time | id | class | x_img | y_img | x_ground | y_ground | visible | inferred |
|---|---|---:|---|---:|---:|---:|---:|---|---|

`inferred = true` rows are interpolated across short within-track gaps.

## Data layout

```
data/
  video/         original clips (gitignored)
  scene/         homography + polygons per video stem
  tracks/        raw_instances + trajectories + features parquet per stem
  behaviors/     segments parquet per stem
models/          sam3.pt and friends (gitignored)
renders/         overlay mp4s, ground-plane plots, atlas/ subdir (gitignored)
tests/           pytest suite
```

## Tests

```bash
.venv/bin/python -m pytest tests/
```

81 tests covering stages 1, 3, 4, and 5. Stages 2, 6, and 7 are exercised
manually since they need either a model checkpoint or produce video/image
output.

## Status

Stages 1–7 implemented end-to-end, verified on `data/video/kidsyard.mp4`
(750 MB playground clip, not committed).

A second clip, `data/video/lookingeast.mp4` (a snowy Paris open-air market;
720×480 anamorphic), is processed through stage 4 plus a `faces` render:
homography calibrated from Google Earth lat/lon, a hand-drawn `market` polygon
set, full-clip SAM 3 inference at 3 fps, trajectories with the static in-stall
vehicle filter, and zone/stall-distance features. Its peripheral parked cars are
kept by choice; no `tree_occlusion` polygon was drawn. Writing the
polygon-dependent (market) behavior rules in stage 5 is the natural next step.
