# _EC

Video analysis of people, cars, and trucks captured by a fixed tripod-mounted
camera looking down on a public space. The pipeline produces clean trajectories
and Whyte-style interpretive behavior labels (linger, conversation,
triangulation, storefront attraction, pedestrian/vehicle conflict, pure flow),
and renders three outputs: a debug film, a behavior atlas, and an "art film"
overlay layer.

The ML layer is instrumental: a promptable video segmentation model produces
masks and track IDs. Everything downstream — geometry, behavior rules,
rendering — is plain Python so the interpretive layer stays legible.

## Pipeline

| Stage | Script | Status | Produces |
|---|---|---|---|
| 1 | `01_calibrate_scene.py` | implemented | Ground-plane homography and static scene polygons |
| 2 | `02_run_vis.py` | implemented | Per-frame masks, bboxes, classes, and track IDs via SAM 3 |
| 3 | `03_build_tracks.py` | stub | Canonical trajectory table with smoothed anchors projected to ground plane |
| 4 | `04_extract_features.py` | stub | Per-track kinematic, persistence, context, and social features |
| 5 | `05_label_behaviors.py` | stub | Rule-based Whyte behavior labels with scores |
| 6 | `06_render_overlays.py` | stub | Debug film and art film overlay layers |
| 7 | `07_make_atlas.py` | stub | Plan-view behavior maps and summaries |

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

### Stage 1 — scene calibration

For each source video, produce a still reference frame, a ground-plane
homography, and labeled scene polygons. Outputs land in
`data/scene/<video_stem>/`.

```bash
# 1. extract a reference frame (frame 600 ~= 10s at 60fps)
python 01_calibrate_scene.py frame --video data/video/kidsyard.mp4 --frame 600
```

```bash
# 2. interactive homography calibration
python 01_calibrate_scene.py homography --video data/video/kidsyard.mp4
```

In the homography window: click >= 4 ground points (6–8 spread across the
frame is better), press `w` to type the world `(x, y)` in meters in the
terminal, `u` to undo, `s` to save, `q` to quit without saving. Saves
`homography.json` and prints the reprojection error.

```bash
# 3. interactive polygon annotation
python 01_calibrate_scene.py polygons --video data/video/kidsyard.mp4
```

Polygon window keys: digit (1–7) selects the label, click adds a vertex, `n`
finishes the current polygon, `u` undoes the last vertex, `d` deletes the
most recent saved polygon, `s` saves all and exits, `q` quits without saving.

Polygon labels (playground-oriented; edit `POLYGON_LABELS` in
`01_calibrate_scene.py` for a different scene type):

1. `play_surface` — main paved/painted ground
2. `play_feature` — play structures, painted circles, equipment
3. `path` — circulation routes
4. `perimeter` — fence, wall, mural
5. `sitting_edge` — sittable edges (planter rims, low walls, benches)
6. `entry` — entrance/exit points
7. `tree_occlusion` — overhead canopy zones where tracking will drop out

Re-running `polygons` on the same video loads any existing polygons so you
can keep adding without redoing prior work.

### Stage 2 — SAM 3 inference

Detect and track concepts across a video (or a temporal slice).

```bash
# tiny smoke test: 5 seconds at 6 fps = 30 frames
python 02_run_vis.py infer \
    --video data/video/kidsyard.mp4 \
    --start-sec 0 --end-sec 5 --fps 6 \
    --prompts person
```

Useful flags:

- `--prompts person car truck` — concept prompts; index in this list becomes the class index in the output
- `--start-sec / --end-sec / --fps` — slice and resample via ffmpeg (preserves tracker continuity better than frame-skipping)
- `--device auto|mps|cuda|cpu` — auto picks the fastest available (MPS on Mac)
- `--checkpoint models/sam3.pt` — path to weights
- `--conf 0.25` — confidence threshold
- `--imgsz 640` — model input size

Outputs:

- `data/tracks/<stem>/raw_instances.parquet` — `frame, time, id, class, score, x1, y1, x2, y2, mask_polygon`
- `data/tracks/<stem>/run_metadata.json` — backend version, prompts, device, fps, counts, elapsed

On frame 0 the script prints both the requested and the actual device, so you
can confirm Ultralytics honored the override:

```
device (requested): mps
device (actual): mps:0
```

If the two differ, the model silently ended up somewhere else.

#### Benchmark (CPU vs MPS)

Time the same slice across devices before committing to a long run:

```bash
python 02_run_vis.py bench \
    --video data/video/kidsyard.mp4 \
    --start-sec 0 --end-sec 2 --fps 6 \
    --prompts person \
    --devices mps cpu \
    --n-frames 8
```

Each device builds a fresh predictor, runs up to `--n-frames`, and is torn
down with `gc.collect()` + cache release before the next. Frame 0 is logged
as warmup; the steady-state mean excludes it. Errors on one device don't
stop the others.

## Trajectory table

The core intermediate dataset, to be written by stage 3:

| frame | time | id | class | x_img | y_img | x_ground | y_ground | visible | inferred |
|---|---|---:|---|---:|---:|---:|---:|---|---|

## Data layout

```
data/
  video/         original clips (gitignored)
  scene/         homography + polygons per video
  tracks/        raw_instances + trajectory parquet per video
  behaviors/     labeled segments per video
models/          sam3.pt and friends (gitignored)
renders/         debug films, overlays, atlases
tests/           pytest suite
```

## Tests

```bash
.venv/bin/python -m pytest tests/
```

Covers stage 1 pure helpers (`scene_dir`, `parse_world_coords`,
`compute_homography`) and `cmd_frame` against a synthetic video. The
interactive subcommands and stage 2 inference are exercised manually —
the former needs a window, the latter needs `sam3.pt`.

## Status

Stages 1 and 2 implemented. Stages 3–7 are stubs that raise
`NotImplementedError`. Next up is stage 3 (track canonicalization), which
consumes `raw_instances.parquet` from stage 2 and the homography from
stage 1.
