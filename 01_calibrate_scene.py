"""Stage 1: scene calibration.

Defines, for a given source video:
  - a ground-plane homography (image pixels -> metric ground plane), built by
    clicking known points on the ground and entering their real-world (x, y)
    coordinates in meters;
  - static scene polygons in image space: play_surface, play_feature, path,
    perimeter, sitting_edge, entry, tree_occlusion.

Outputs JSON under data/scene/<video_stem>/ so they can be hand-edited and
version-controlled.

Subcommands:
  frame       extract a still reference frame from the video
  homography  interactive ground-plane homography calibration
  polygons    interactive labeled polygon annotation

Run `frame` first; `homography` and `polygons` both read reference_frame.png.

Outputs:
  data/scene/<video_stem>/reference_frame.png
  data/scene/<video_stem>/homography.json
  data/scene/<video_stem>/polygons.json
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


POLYGON_LABELS = [
    "play_surface",    # main paved/painted ground area where play happens
    "play_feature",    # specific play structures, painted circles, equipment
    "path",            # circulation routes through or around the space
    "perimeter",       # fence, wall, mural - physical/visual boundary
    "sitting_edge",    # sittable edges: planter rims, low walls, benches
    "entry",           # entrance/exit points
    "tree_occlusion",  # overhead canopy zones where tracking will drop out
]

# distinct BGR colors per label
POLYGON_COLORS = [
    (75, 180, 60),
    (49, 130, 245),
    (25, 225, 255),
    (216, 99, 67),
    (230, 50, 245),
    (40, 110, 170),
    (255, 255, 100),
]


def scene_dir(video_path: Path) -> Path:
    return Path("data/scene") / video_path.stem


def parse_world_coords(s: str) -> tuple[float, float] | None:
    """Parse "x y" or "x,y" (with arbitrary whitespace) into (float, float).

    Returns None if the input does not contain exactly two parseable numbers.
    """
    parts = s.replace(",", " ").split()
    if len(parts) != 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def compute_homography(
    points_pixel: list[tuple[float, float]],
    points_world: list[tuple[float, float]],
):
    """Solve image -> ground-plane homography and report reprojection errors.

    Returns (H, errors): H is a 3x3 float ndarray, errors is a 1D ndarray of
    per-point Euclidean reprojection error in world units. Returns
    (None, None) if cv2 cannot solve (e.g. degenerate point set).
    """
    src = np.array(points_pixel, dtype=np.float64)
    dst = np.array(points_world, dtype=np.float64)
    H, _ = cv2.findHomography(src, dst, method=0)
    if H is None:
        return None, None
    src_h = np.hstack([src, np.ones((len(src), 1))])
    proj = (H @ src_h.T).T
    proj = proj[:, :2] / proj[:, 2:3]
    errors = np.linalg.norm(proj - dst, axis=1)
    return H, errors


def cmd_frame(args: argparse.Namespace) -> int:
    video_path = Path(args.video)
    out_dir = scene_dir(video_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"could not open {video_path}", file=sys.stderr)
        return 1
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.frame < 0 or args.frame >= total:
        print(f"frame {args.frame} out of range [0, {total})", file=sys.stderr)
        cap.release()
        return 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        print(f"could not read frame {args.frame}", file=sys.stderr)
        return 1

    out_path = out_dir / "reference_frame.png"
    cv2.imwrite(str(out_path), frame)
    print(f"wrote {out_path} ({frame.shape[1]}x{frame.shape[0]}) from frame {args.frame}/{total}")
    print(f"next: python 01_calibrate_scene.py homography --video {args.video}")
    return 0


def _load_reference_frame(video_path: Path):
    ref_path = scene_dir(video_path) / "reference_frame.png"
    if not ref_path.exists():
        print(f"reference frame not found at {ref_path}; run `frame` first", file=sys.stderr)
        return None
    frame = cv2.imread(str(ref_path))
    if frame is None:
        print(f"could not read {ref_path}", file=sys.stderr)
        return None
    return frame


def cmd_homography(args: argparse.Namespace) -> int:
    video_path = Path(args.video)
    frame = _load_reference_frame(video_path)
    if frame is None:
        return 1

    points_px: list[tuple[int, int]] = []
    points_world: list[tuple[float, float]] = []
    pending_click: list = [None]

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pending_click[0] = (x, y)

    win = "homography  [click points | 'w' enter world | 'u' undo | 's' save | 'q' quit]"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_click)

    print()
    print("HOMOGRAPHY CALIBRATION")
    print("  Click ground-plane points (>=4, ideally 6-8 spread across the frame).")
    print("  After each click, press 'w' in the image window, then type the")
    print("  world (x, y) in METERS in this terminal. Pick any consistent origin.")
    print("  Keys: 'u' undo last  'd' delete confirmed point  's' save  'q' quit")
    print()

    while True:
        display = frame.copy()
        for i, (px, py) in enumerate(points_px):
            confirmed = i < len(points_world)
            color = (0, 255, 0) if confirmed else (0, 165, 255)
            cv2.circle(display, (px, py), 8, color, -1)
            cv2.circle(display, (px, py), 8, (0, 0, 0), 1)
            if confirmed:
                wx, wy = points_world[i]
                label = f"{i + 1}  ({wx:g},{wy:g})"
            else:
                label = f"{i + 1}  press 'w'"
            cv2.putText(display, label, (px + 12, py - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        cv2.imshow(win, display)
        key = cv2.waitKey(30) & 0xFF

        if pending_click[0] is not None:
            px, py = pending_click[0]
            pending_click[0] = None
            points_px.append((px, py))
            print(f"  point {len(points_px)}: pixel=({px}, {py})  -> press 'w' to enter world")

        if key == 255:
            continue
        if key == ord('w'):
            if len(points_world) >= len(points_px):
                print("  no pending pixel point; click on the image first")
                continue
            idx = len(points_world) + 1
            try:
                raw = input(f"  point {idx} world (x_m y_m): ").strip()
            except EOFError:
                print()
                continue
            parsed = parse_world_coords(raw)
            if parsed is None:
                print("  expected two numbers; not recorded")
                continue
            xm, ym = parsed
            points_world.append((xm, ym))
            print(f"  recorded: point {idx} world=({xm:g}, {ym:g})")
        elif key == ord('u'):
            if len(points_px) > len(points_world):
                points_px.pop()
                print("  undo: dropped pending pixel point")
            elif points_px:
                points_px.pop()
                points_world.pop()
                print(f"  undo: dropped confirmed point  (now {len(points_px)} total)")
        elif key == ord('s'):
            if len(points_world) != len(points_px):
                print("  some pixel points have no world coords; press 'w' or 'u'")
                continue
            if len(points_world) < 4:
                print(f"  need >=4 confirmed points, have {len(points_world)}")
                continue
            break
        elif key == ord('q'):
            print("  quit without saving")
            cv2.destroyAllWindows()
            return 1

    cv2.destroyAllWindows()

    H, errors = compute_homography(points_px, points_world)
    if H is None:
        print("homography computation failed (degenerate point set?)", file=sys.stderr)
        return 1

    print()
    n = len(points_px)
    print(f"  computed homography from {n} points")
    print(f"  reprojection error (m): mean={errors.mean():.3f}  max={errors.max():.3f}")
    if n < 6:
        print(f"  note: only {n} points used; 6-8 spread across the frame is more stable")

    out_path = scene_dir(video_path) / "homography.json"
    out_path.write_text(json.dumps({
        "points_pixel": [list(p) for p in points_px],
        "points_world": [list(p) for p in points_world],
        "homography": H.tolist(),
        "reprojection_error_m": {
            "mean": float(errors.mean()),
            "max": float(errors.max()),
            "per_point": [float(e) for e in errors],
        },
    }, indent=2))
    print(f"  wrote {out_path}")
    print(f"  next: python 01_calibrate_scene.py polygons --video {args.video}")
    return 0


def cmd_polygons(args: argparse.Namespace) -> int:
    video_path = Path(args.video)
    frame = _load_reference_frame(video_path)
    if frame is None:
        return 1

    out_path = scene_dir(video_path) / "polygons.json"
    if out_path.exists():
        polygons = json.loads(out_path.read_text()).get("polygons", [])
        print(f"loaded {len(polygons)} existing polygons from {out_path}")
    else:
        polygons = []

    current_vertices: list[tuple[int, int]] = []
    current_label_idx = 0
    pending_click: list = [None]

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pending_click[0] = (x, y)

    win = "polygons  [digit: label | click: vertex | 'n' finish | 'u' undo vertex | 'd' delete polygon | 's' save | 'q' quit]"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_click)

    print()
    print("POLYGON ANNOTATION")
    print("  Labels (press digit to select current label):")
    for i, lbl in enumerate(POLYGON_LABELS, 1):
        print(f"    {i}: {lbl}")
    print("  Click vertices, press 'n' to close & save the polygon, then start the next.")
    print("  'u' undo last vertex   'd' delete most recent saved polygon   's' save & exit   'q' quit")
    print()

    while True:
        display = frame.copy()

        for poly in polygons:
            label = poly["label"]
            idx = POLYGON_LABELS.index(label) if label in POLYGON_LABELS else 0
            color = POLYGON_COLORS[idx % len(POLYGON_COLORS)]
            pts = np.array(poly["vertices"], dtype=np.int32)
            overlay = display.copy()
            cv2.fillPoly(overlay, [pts], color)
            display = cv2.addWeighted(overlay, 0.25, display, 0.75, 0)
            cv2.polylines(display, [pts], True, color, 2)
            cx, cy = pts.mean(axis=0).astype(int)
            cv2.putText(display, label, (int(cx), int(cy)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if current_vertices:
            color = POLYGON_COLORS[current_label_idx % len(POLYGON_COLORS)]
            pts = np.array(current_vertices, dtype=np.int32)
            cv2.polylines(display, [pts], False, color, 2)
            for vx, vy in current_vertices:
                cv2.circle(display, (vx, vy), 5, color, -1)

        hud = (f"label: {POLYGON_LABELS[current_label_idx]}  "
               f"vertices: {len(current_vertices)}  saved polygons: {len(polygons)}")
        cv2.rectangle(display, (0, 0), (display.shape[1], 32), (0, 0, 0), -1)
        cv2.putText(display, hud, (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow(win, display)
        key = cv2.waitKey(30) & 0xFF

        if pending_click[0] is not None:
            current_vertices.append(pending_click[0])
            pending_click[0] = None

        if key == 255:
            continue
        if ord('1') <= key <= ord('9'):
            idx = key - ord('1')
            if idx < len(POLYGON_LABELS):
                current_label_idx = idx
                print(f"  label -> {POLYGON_LABELS[idx]}")
        elif key == ord('n'):
            if len(current_vertices) >= 3:
                polygons.append({
                    "label": POLYGON_LABELS[current_label_idx],
                    "vertices": [list(v) for v in current_vertices],
                })
                print(f"  saved polygon: {POLYGON_LABELS[current_label_idx]} ({len(current_vertices)} vertices)")
                current_vertices = []
            else:
                print(f"  need >=3 vertices, have {len(current_vertices)}")
        elif key == ord('u'):
            if current_vertices:
                current_vertices.pop()
        elif key == ord('d'):
            if polygons:
                removed = polygons.pop()
                print(f"  deleted polygon: {removed['label']}")
        elif key == ord('s'):
            if current_vertices:
                print("  finish or drop the current polygon first ('n' to save, 'u' repeatedly to discard)")
                continue
            break
        elif key == ord('q'):
            print("  quit without saving")
            cv2.destroyAllWindows()
            return 1

    cv2.destroyAllWindows()
    out_path.write_text(json.dumps({"polygons": polygons}, indent=2))
    print(f"  wrote {out_path} ({len(polygons)} polygons)")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    pf = sub.add_parser("frame", help="extract reference still frame")
    pf.add_argument("--video", required=True, help="path to source video")
    pf.add_argument("--frame", type=int, default=0, help="frame index to extract (default: 0)")
    pf.set_defaults(func=cmd_frame)

    ph = sub.add_parser("homography", help="interactive homography calibration")
    ph.add_argument("--video", required=True, help="path to source video")
    ph.set_defaults(func=cmd_homography)

    pp = sub.add_parser("polygons", help="interactive polygon annotation")
    pp.add_argument("--video", required=True, help="path to source video")
    pp.set_defaults(func=cmd_polygons)

    return p.parse_args()


def main(args: argparse.Namespace) -> int:
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main(parse_args()) or 0)
