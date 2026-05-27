"""Stage 2: video instance segmentation and tracking.

Runs SAM 3 (via the Ultralytics wrapper) on a video clip using concept
prompts ("person", "car", "truck", ...) and exports per-frame instance
records with stable track IDs.

Subcommands:
  infer   run SAM 3 over a video (or a temporal slice) and write parquet
  bench   time inference on the same slice across multiple devices (mps vs cpu)

Outputs:
  data/tracks/<video_stem>/raw_instances.parquet
      columns: frame, time, id, class, score, x1, y1, x2, y2, mask_polygon
      mask_polygon is a list[list[float]] of (x, y) vertices in image pixels.
  data/tracks/<video_stem>/run_metadata.json
      backend version, prompts, device, conf, imgsz, fps, counts, timings

Checkpoint:
  sam3.pt must be downloaded manually from huggingface.co/facebook/sam3 after
  accepting the license. Default search path: models/sam3.pt.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


DEFAULT_PROMPTS = ["person", "car", "truck"]
DEFAULT_CHECKPOINT = "models/sam3.pt"


def tracks_dir(video_path: Path) -> Path:
    return Path("data/tracks") / video_path.stem


def pick_device(requested: str) -> str:
    """Resolve --device 'auto' to mps|cuda|cpu, or pass through an explicit choice."""
    if requested != "auto":
        return requested
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def detect_fps(video_path: Path) -> float:
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return float(fps) if fps and fps > 0 else 30.0


def validate_inputs(video: Path, ckpt: Path) -> int:
    """Check video + checkpoint exist. Returns 0 on OK, 1 with stderr message on error."""
    if not video.exists():
        print(f"video not found: {video}", file=sys.stderr)
        return 1
    if not ckpt.exists():
        print(f"checkpoint not found: {ckpt}", file=sys.stderr)
        print("download via:", file=sys.stderr)
        print("  hf auth login   # paste a token from huggingface.co/settings/tokens", file=sys.stderr)
        print("  hf download facebook/sam3 sam3.pt --local-dir models/", file=sys.stderr)
        return 1
    return 0


def configure_mps_env(device: str) -> None:
    """Allow CPU fallback for SAM ops that lack an MPS kernel."""
    if device == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def build_predictor(checkpoint: Path, device: str, conf: float, imgsz: int):
    """Construct a SAM3VideoSemanticPredictor with our standard overrides."""
    from ultralytics.models.sam import SAM3VideoSemanticPredictor
    overrides = dict(
        conf=conf,
        task="segment",
        mode="predict",
        imgsz=imgsz,
        model=str(checkpoint),
        device=device,
        half=False,  # MPS fp16 is unreliable across SAM ops
        save=False,
        verbose=False,
    )
    return SAM3VideoSemanticPredictor(overrides=overrides)


def model_device(predictor) -> str:
    """Best-effort lookup of the device the model actually ended up on.

    The Ultralytics AutoBackend wraps the real nn.Module; parameters() reaches
    through. If introspection fails we fall back to the wrapper's .device.
    """
    try:
        return str(next(predictor.model.parameters()).device)
    except (StopIteration, AttributeError, TypeError):
        return str(getattr(getattr(predictor, "model", None), "device", "unknown"))


def slice_video(input_path: Path, output_path: Path,
                start_sec: float | None, end_sec: float | None,
                target_fps: float | None) -> None:
    """Use ffmpeg to write a trimmed/resampled copy of input_path to output_path.

    Re-encodes with libx264 so frame timing is exact (stream-copy can miss
    GOP boundaries). The output is small and short-lived.
    """
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if start_sec is not None:
        cmd += ["-ss", f"{start_sec}"]
    cmd += ["-i", str(input_path)]
    if end_sec is not None:
        duration = end_sec - (start_sec or 0.0)
        cmd += ["-t", f"{duration}"]
    if target_fps is not None:
        cmd += ["-r", f"{target_fps}"]
    cmd += [
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-an",  # drop audio
        str(output_path),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError:
        sys.exit("ffmpeg not found on PATH (needed for --start-sec / --end-sec / --fps)")
    except subprocess.CalledProcessError as e:
        sys.exit(f"ffmpeg failed: {e.stderr.strip()}")


def prepare_source(video: Path, start_sec: float | None, end_sec: float | None,
                   target_fps: float | None, out_dir: Path):
    """Slice the source video to a tempfile if any slice arg is given.

    Returns (source_path, source_fps, cleanup_fn). cleanup_fn deletes the
    tempfile (or is a no-op for the full-clip path). Always call cleanup_fn
    in a finally block.
    """
    needs_slice = (start_sec is not None or end_sec is not None or target_fps is not None)
    if not needs_slice:
        return video, detect_fps(video), (lambda: None)

    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False, dir=str(out_dir))
    slice_path = Path(tmp.name)
    tmp.close()
    print(f"slicing video -> {slice_path.name}  "
          f"(start={start_sec}, end={end_sec}, fps={target_fps})")
    slice_video(video, slice_path, start_sec, end_sec, target_fps)
    source_fps = target_fps if target_fps is not None else detect_fps(video)

    def cleanup():
        try:
            slice_path.unlink()
        except OSError:
            pass

    return slice_path, source_fps, cleanup


def cmd_infer(args: argparse.Namespace) -> int:
    video = Path(args.video)
    ckpt = Path(args.checkpoint)
    rc = validate_inputs(video, ckpt)
    if rc:
        return rc

    out_dir = tracks_dir(video)
    out_dir.mkdir(parents=True, exist_ok=True)
    source_path, source_fps, cleanup = prepare_source(
        video, args.start_sec, args.end_sec, args.fps, out_dir)

    device = pick_device(args.device)
    print(f"device (requested): {device}")
    configure_mps_env(device)

    from ultralytics import __version__ as ultralytics_version
    print(f"prompts: {args.prompts}")
    predictor = build_predictor(ckpt, device, args.conf, args.imgsz)

    records: list[dict] = []
    frame_idx = 0
    instance_count = 0
    t_start = time.time()
    device_logged = False

    try:
        for r in predictor(source=str(source_path), text=args.prompts, stream=True):
            if not device_logged:
                print(f"device (actual): {model_device(predictor)}")
                device_logged = True
            time_s = frame_idx / source_fps
            if r.boxes is None or len(r.boxes) == 0:
                frame_idx += 1
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            ids = (r.boxes.id.cpu().numpy().astype(int)
                   if r.boxes.id is not None
                   else np.full(len(xyxy), -1, dtype=int))
            clses = r.boxes.cls.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
            polys = r.masks.xy if r.masks is not None else [None] * len(xyxy)

            for i in range(len(xyxy)):
                cls_idx = int(clses[i])
                cls_name = (args.prompts[cls_idx]
                            if 0 <= cls_idx < len(args.prompts)
                            else str(cls_idx))
                poly = polys[i] if i < len(polys) else None
                records.append({
                    "frame": frame_idx,
                    "time": time_s,
                    "id": int(ids[i]),
                    "class": cls_name,
                    "score": float(confs[i]),
                    "x1": float(xyxy[i, 0]),
                    "y1": float(xyxy[i, 1]),
                    "x2": float(xyxy[i, 2]),
                    "y2": float(xyxy[i, 3]),
                    "mask_polygon": (poly.tolist() if poly is not None else None),
                })
                instance_count += 1
            frame_idx += 1
            if frame_idx % 50 == 0:
                elapsed = time.time() - t_start
                print(f"  frame {frame_idx}  instances={instance_count}  "
                      f"elapsed={elapsed:.1f}s  "
                      f"({frame_idx / elapsed:.2f} fps)")
    finally:
        cleanup()

    elapsed = time.time() - t_start
    print(f"done: {frame_idx} frames, {instance_count} instances, {elapsed:.1f}s")

    import polars as pl
    df = pl.DataFrame(records) if records else pl.DataFrame(schema={
        "frame": pl.Int64, "time": pl.Float64, "id": pl.Int64,
        "class": pl.Utf8, "score": pl.Float64,
        "x1": pl.Float64, "y1": pl.Float64, "x2": pl.Float64, "y2": pl.Float64,
        "mask_polygon": pl.List(pl.List(pl.Float64)),
    })
    out_parquet = out_dir / "raw_instances.parquet"
    df.write_parquet(out_parquet)
    print(f"wrote {out_parquet} ({len(records)} rows)")

    meta = {
        "source_video": str(video),
        "sliced": source_path != video,
        "start_sec": args.start_sec,
        "end_sec": args.end_sec,
        "target_fps": args.fps,
        "source_fps": source_fps,
        "prompts": args.prompts,
        "device": device,
        "conf": args.conf,
        "imgsz": args.imgsz,
        "checkpoint": str(ckpt),
        "ultralytics_version": ultralytics_version,
        "frame_count": frame_idx,
        "instance_count": instance_count,
        "elapsed_sec": elapsed,
        "fps_throughput": (frame_idx / elapsed) if elapsed > 0 else None,
    }
    out_meta = out_dir / "run_metadata.json"
    out_meta.write_text(json.dumps(meta, indent=2))
    print(f"wrote {out_meta}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    """Time SAM 3 inference on the same slice across one or more devices."""
    video = Path(args.video)
    ckpt = Path(args.checkpoint)
    rc = validate_inputs(video, ckpt)
    if rc:
        return rc

    out_dir = tracks_dir(video)
    out_dir.mkdir(parents=True, exist_ok=True)
    source_path, _, cleanup = prepare_source(
        video, args.start_sec, args.end_sec, args.fps, out_dir)

    import gc
    import torch

    results: dict[str, dict] = {}
    try:
        for device in args.devices:
            print()
            print(f"=== device: {device} ===")
            configure_mps_env(device)
            predictor = build_predictor(ckpt, device, args.conf, args.imgsz)

            per_frame = []
            actual = None
            try:
                t_prev = time.time()
                for i, _ in enumerate(predictor(source=str(source_path),
                                                 text=args.prompts, stream=True)):
                    t_now = time.time()
                    per_frame.append(t_now - t_prev)
                    t_prev = t_now
                    if i == 0:
                        actual = model_device(predictor)
                        print(f"  model on device: {actual}  (frame 0 took {per_frame[0]:.2f}s incl. warmup)")
                    else:
                        print(f"  frame {i}: {per_frame[-1]:.2f}s")
                    if i + 1 >= args.n_frames:
                        break
            except Exception as e:
                print(f"  FAILED on {device}: {type(e).__name__}: {e}")
                results[device] = {"error": str(e), "actual_device": actual,
                                   "per_frame": per_frame}
                continue
            finally:
                del predictor
                gc.collect()
                if device == "mps" and hasattr(torch, "mps"):
                    torch.mps.empty_cache()
                elif device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()

            warmup = per_frame[0] if per_frame else None
            steady = per_frame[1:]
            steady_mean = float(np.mean(steady)) if steady else None
            results[device] = {
                "actual_device": actual,
                "warmup_sec": warmup,
                "steady_mean_sec": steady_mean,
                "steady_n": len(steady),
                "per_frame": per_frame,
            }
    finally:
        cleanup()

    print()
    print("=== BENCHMARK RESULTS ===")
    print(f"{'device':<8} {'actual':<14} {'warmup':>10}  {'steady avg':>12}  {'fps':>8}  {'n':>4}")
    print("-" * 64)
    for device, r in results.items():
        if "error" in r:
            print(f"{device:<8} {str(r.get('actual_device') or '-'):<14} ERROR: {r['error']}")
            continue
        steady = r["steady_mean_sec"]
        fps = (1.0 / steady) if (steady and steady > 0) else None
        warm_s = f"{r['warmup_sec']:.2f}s" if r["warmup_sec"] is not None else "-"
        steady_s = f"{steady:.2f}s" if steady is not None else "-"
        fps_s = f"{fps:.2f}" if fps is not None else "-"
        print(f"{device:<8} {str(r['actual_device']):<14} {warm_s:>10}  {steady_s:>12}  {fps_s:>8}  {r['steady_n']:>4}")
    print()
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    pi = sub.add_parser("infer", help="run SAM 3 over a video clip")
    pi.add_argument("--video", required=True, help="path to source video")
    pi.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPTS,
                    help="concept prompts (default: person car truck)")
    pi.add_argument("--start-sec", type=float, default=None,
                    help="start of slice in seconds (default: full clip)")
    pi.add_argument("--end-sec", type=float, default=None,
                    help="end of slice in seconds (default: full clip)")
    pi.add_argument("--fps", type=float, default=None,
                    help="resample slice to this fps; preserves tracker continuity")
    pi.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                    help=f"path to sam3.pt (default: {DEFAULT_CHECKPOINT})")
    pi.add_argument("--device", default="auto",
                    help="auto|mps|cuda|cpu (default: auto)")
    pi.add_argument("--conf", type=float, default=0.25,
                    help="confidence threshold (default: 0.25)")
    pi.add_argument("--imgsz", type=int, default=640,
                    help="model input size (default: 640)")
    pi.set_defaults(func=cmd_infer)

    pb = sub.add_parser("bench", help="time SAM 3 inference across devices")
    pb.add_argument("--video", required=True, help="path to source video")
    pb.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPTS,
                    help="concept prompts (default: person car truck)")
    pb.add_argument("--start-sec", type=float, default=0.0,
                    help="start of slice in seconds (default: 0.0)")
    pb.add_argument("--end-sec", type=float, default=2.0,
                    help="end of slice in seconds (default: 2.0)")
    pb.add_argument("--fps", type=float, default=6.0,
                    help="resample slice to this fps (default: 6.0)")
    pb.add_argument("--n-frames", type=int, default=8,
                    help="max frames per device; frame 0 is warmup (default: 8)")
    pb.add_argument("--devices", nargs="+", default=["mps", "cpu"],
                    help="devices to benchmark in order (default: mps cpu)")
    pb.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                    help=f"path to sam3.pt (default: {DEFAULT_CHECKPOINT})")
    pb.add_argument("--conf", type=float, default=0.25,
                    help="confidence threshold (default: 0.25)")
    pb.add_argument("--imgsz", type=int, default=640,
                    help="model input size (default: 640)")
    pb.set_defaults(func=cmd_bench)

    return p.parse_args()


def main(args: argparse.Namespace) -> int:
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main(parse_args()) or 0)
