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
| 4 | `04_extract_features.py` | implemented | Per-frame kinematics, dwell, social features |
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

### Stage 1 — scene calibration

For each source video, extract a still reference frame, define a ground-plane
homography by clicking points, and optionally draw labeled scene polygons.

```bash
# 1. extract a reference frame
python 01_calibrate_scene.py frame --video data/video/kidsyard.mp4 --frame 600

# 2. interactive homography calibration
python 01_calibrate_scene.py homography --video data/video/kidsyard.mp4

# 3. (optional) interactive polygon annotation
python 01_calibrate_scene.py polygons --video data/video/kidsyard.mp4
```

Homography window keys: click ground points, press `w` to type the world `(x, y)`
in meters in the terminal, `u` to undo, `s` to save, `q` to quit. 4 points is
the math minimum; 6–8 spread across the frame is much more stable.

Polygon labels are currently a playground-oriented constant in
`01_calibrate_scene.py` (`play_surface`, `play_feature`, `path`, `perimeter`,
`sitting_edge`, `entry`, `tree_occlusion`). Edit `POLYGON_LABELS` per scene
type — a street market would use a different set entirely.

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

Tunable: `--stationary-speed`, `--dwell-windows`, `--neighbor-radius`.

### Stage 5 — behavior labels

```bash
python 05_label_behaviors.py --video-stem kidsyard
```

Polygon-independent rules:

- **linger** — `dwell_radius_5s <= max` for ≥ N seconds
- **pure_flow** — `speed_mps >= min` for ≥ N seconds, cumulative heading change bounded
- **conversation** — two tracks both with low dwell + pairwise distance ≤ R for ≥ N seconds

Polygon-dependent rules (`sit_candidate`, `play_feature_attractor`,
`triangulation`) are intentionally not implemented; they'll slot in once
`polygons.json` exists for a scene.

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

60 tests covering stages 1, 3, 4, and 5. Stages 2, 6, and 7 are exercised
manually since they need either a model checkpoint or produce video/image
output.

## Status

Stages 1–7 implemented end-to-end, verified on `data/video/kidsyard.mp4`
(750 MB clip, not committed). Polygon-dependent behavior rules (sit candidate,
attractor near a play feature, triangulation) are the natural next extension
once polygons are drawn for a clip.
