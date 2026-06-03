"""Stage 1: scene calibration.

Defines, for a given source video:
  - a ground-plane homography (image pixels -> metric ground plane), built by
    clicking known points on the ground and entering their real-world position,
    either as arbitrary (x, y) meters or as Google Earth lat/lon projected to a
    local east-north metric plane (--coords latlon). Correspondences can also be
    supplied non-interactively from a JSON file (--points file.json);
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
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np

# WGS84 mean Earth radius (m), for local equirectangular projection.
_EARTH_R = 6378137.0


# Per-scene polygon vocabularies. Each scene type annotates a different set of
# static ground regions; behavior rules in stage 5 are written against these
# label names. Select with `polygons --labelset <name>`.
LABEL_SETS = {
    "playground": [
        "play_surface",    # main paved/painted ground area where play happens
        "play_feature",    # specific play structures, painted circles, equipment
        "path",            # circulation routes through or around the space
        "perimeter",       # fence, wall, mural - physical/visual boundary
        "sitting_edge",    # sittable edges: planter rims, low walls, benches
        "entry",           # entrance/exit points
        "tree_occlusion",  # overhead canopy zones where tracking will drop out
    ],
    "street": [
        "sidewalk",        # pedestrian walking zone alongside the roadway
        "roadway",         # vehicle travel lanes
        "crosswalk",       # marked pedestrian crossing / ped-vehicle conflict zone
        "parking_lane",    # curbside row where vehicles park (the snowed-in cars)
        "curb_edge",       # curb / standable-sittable street edge (Whyte: edges)
        "building_edge",   # storefront / building frontage along the street
        "entry",           # doorways, corners, frame edges where people enter/exit
        "tree_occlusion",  # street-tree canopy zones where tracking drops out
    ],
    "market": [
        "market_stall",    # stall / tent structures (attract dwell, occlude ground)
        "aisle",           # pedestrian circulation between stall rows
        "building_edge",   # building frontage bounding the market (e.g. stone hall)
        "roadway",         # vehicle area / delivery edge
        "sidewalk",        # pedestrian walkway at the market's edges
        "entry",           # market entrances / frame edges where people enter/exit
        "perimeter",       # outer boundary: fence, wall, railing
        "tree_occlusion",  # foreground tree canopy where tracking drops out
    ],
}

# Default vocabulary; kept as a name so existing callers/tests still resolve it.
POLYGON_LABELS = LABEL_SETS["playground"]

# distinct BGR colors, indexed by label position (cycles if a set is longer)
POLYGON_COLORS = [
    (75, 180, 60),
    (49, 130, 245),
    (25, 225, 255),
    (216, 99, 67),
    (230, 50, 245),
    (40, 110, 170),
    (255, 255, 100),
    (180, 120, 255),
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


# One DMS coordinate: degrees (°), optional minutes ('), optional seconds ("),
# then a hemisphere letter. Tolerates ASCII or Unicode prime/degree symbols.
_DMS_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*[°d]"
    r"(?:\s*(\d+(?:\.\d+)?)\s*['′m])?"
    r"(?:\s*(\d+(?:\.\d+)?)\s*[\"″s]?)?"
    r"\s*([NSEWnsew])",
    re.IGNORECASE,
)


def _dms_to_deg(deg, minutes, seconds, hemi):
    val = float(deg) + float(minutes or 0) / 60.0 + float(seconds or 0) / 3600.0
    if hemi.upper() in ("S", "W"):
        val = -val
    return val, hemi.upper()


def parse_latlon(s: str) -> tuple[float, float] | None:
    """Parse a lat/lon string into (lat, lon) decimal degrees, or None.

    Accepts Google Earth DMS such as  48°49'47.64"N 2°22'04.96"E  (the two
    coordinates may appear in either order, lat-first or lon-first), and plain
    decimal pairs such as  48.8299 2.3680  or  48.8299,-2.3680 .
    """
    matches = _DMS_RE.findall(s)
    if len(matches) == 2:
        coords = [_dms_to_deg(*m) for m in matches]
        lat = next((v for v, h in coords if h in ("N", "S")), None)
        lon = next((v for v, h in coords if h in ("E", "W")), None)
        if lat is not None and lon is not None:
            return lat, lon
        return None
    return parse_world_coords(s)  # decimal fallback: treated as (lat, lon)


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


def latlon_to_local_m(
    points_latlon: list[tuple[float, float]],
    origin: tuple[float, float],
) -> list[tuple[float, float]]:
    """Project (lat, lon) in degrees to a local east-north metric plane.

    Equirectangular approximation about `origin` (lat0, lon0): for a site tens
    of metres across this is accurate to well under a millimetre, far below the
    homography's own reprojection error. Returns (x_east_m, y_north_m) per point.
    """
    lat0, lon0 = origin
    cos_lat0 = math.cos(math.radians(lat0))
    out = []
    for lat, lon in points_latlon:
        x_east = _EARTH_R * math.radians(lon - lon0) * cos_lat0
        y_north = _EARTH_R * math.radians(lat - lat0)
        out.append((x_east, y_north))
    return out


def _write_homography(
    video_path: Path,
    points_px: list[tuple[float, float]],
    points_world: list[tuple[float, float]],
    extra: dict | None = None,
) -> Path | None:
    """Solve, report, and persist the homography. Returns the output path or None."""
    H, errors = compute_homography(points_px, points_world)
    if H is None:
        print("homography computation failed (degenerate point set?)", file=sys.stderr)
        return None

    n = len(points_px)
    print()
    print(f"  computed homography from {n} points")
    print(f"  reprojection error (m): mean={errors.mean():.3f}  max={errors.max():.3f}")
    if n < 6:
        print(f"  note: only {n} points used; 6-8 spread across the frame is more stable")

    payload = {
        "points_pixel": [list(p) for p in points_px],
        "points_world": [list(p) for p in points_world],
        "homography": H.tolist(),
        "reprojection_error_m": {
            "mean": float(errors.mean()),
            "max": float(errors.max()),
            "per_point": [float(e) for e in errors],
        },
    }
    if extra:
        payload.update(extra)

    out_path = scene_dir(video_path) / "homography.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"  wrote {out_path}")
    return out_path


def _homography_from_file(video_path: Path, points_path: Path, coords: str) -> int:
    """Build the homography non-interactively from a JSON correspondence file.

    Expected format:
      {
        "points": [
          {"pixel": [x, y], "latlon": [lat, lon], "name": "NW curb corner"},
          ...
        ],
        "origin": [lat, lon]   # optional (latlon mode); defaults to first point
      }
    Each "latlon" may be a [lat, lon] decimal pair or a DMS string such as
    "48°49'47.64\"N 2°22'04.96\"E". In `meters` mode supply "world": [x_m, y_m]
    per point instead of "latlon".
    """
    if not points_path.exists():
        print(f"points file not found: {points_path}", file=sys.stderr)
        return 1
    data = json.loads(points_path.read_text())
    pts = data.get("points", [])
    if len(pts) < 4:
        print(f"need >=4 points, got {len(pts)}", file=sys.stderr)
        return 1

    def coerce_latlon(v):
        if isinstance(v, str):
            ll = parse_latlon(v)
            if ll is None:
                raise ValueError(f"could not parse lat/lon: {v!r}")
            return ll
        return tuple(v)

    points_px = [tuple(p["pixel"]) for p in pts]
    extra: dict = {"coord_mode": coords}
    if coords == "latlon":
        latlon = [coerce_latlon(p["latlon"]) for p in pts]
        origin = coerce_latlon(data["origin"]) if "origin" in data else latlon[0]
        points_world = latlon_to_local_m(latlon, origin)
        extra["origin_latlon"] = list(origin)
        extra["points_latlon"] = [list(ll) for ll in latlon]
    else:
        points_world = [tuple(p["world"]) for p in pts]
    if any(p.get("name") for p in pts):
        extra["point_names"] = [p.get("name", "") for p in pts]

    out = _write_homography(video_path, points_px, points_world, extra)
    if out is None:
        return 1
    print(f"  next: python 01_calibrate_scene.py polygons --video {video_path}")
    return 0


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

    if getattr(args, "points", None):
        return _homography_from_file(video_path, Path(args.points), args.coords)

    frame = _load_reference_frame(video_path)
    if frame is None:
        return 1

    latlon_mode = args.coords == "latlon"
    points_px: list[tuple[int, int]] = []
    points_world: list[tuple[float, float]] = []  # (x_m, y_m) or (lat, lon) until save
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
    if latlon_mode:
        print("  After each click, press 'w' in the image window, then type the")
        print("  point's LATITUDE and LONGITUDE (from Google Earth) in this terminal.")
        print("  At save time they are projected to a local east-north metric plane,")
        print("  with the first point as the origin.")
    else:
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
            prompt = "lat lon  e.g. 48°49'47.64\"N 2°22'04.96\"E" if latlon_mode else "x_m y_m"
            try:
                raw = input(f"  point {idx} world ({prompt}): ").strip()
            except EOFError:
                print()
                continue
            parsed = parse_latlon(raw) if latlon_mode else parse_world_coords(raw)
            if parsed is None:
                print("  could not parse coordinates; not recorded")
                continue
            a, b = parsed
            points_world.append((a, b))
            kind = "latlon" if latlon_mode else "world"
            print(f"  recorded: point {idx} {kind}=({a:g}, {b:g})")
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

    extra: dict = {"coord_mode": args.coords}
    if latlon_mode:
        origin = points_world[0]
        extra["origin_latlon"] = list(origin)
        extra["points_latlon"] = [list(ll) for ll in points_world]
        points_world = latlon_to_local_m(points_world, origin)

    if _write_homography(video_path, points_px, points_world, extra) is None:
        return 1
    print(f"  next: python 01_calibrate_scene.py polygons --video {args.video}")
    return 0


def cmd_polygons(args: argparse.Namespace) -> int:
    video_path = Path(args.video)
    frame = _load_reference_frame(video_path)
    if frame is None:
        return 1

    labels = LABEL_SETS[args.labelset]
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
    print(f"POLYGON ANNOTATION  (labelset: {args.labelset})")
    print("  Labels (press digit to select current label):")
    for i, lbl in enumerate(labels, 1):
        print(f"    {i}: {lbl}")
    print("  Click vertices, press 'n' to close & save the polygon, then start the next.")
    print("  'u' undo last vertex   'd' delete most recent saved polygon   's' save & exit   'q' quit")
    print()

    while True:
        display = frame.copy()

        for poly in polygons:
            label = poly["label"]
            idx = labels.index(label) if label in labels else 0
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

        hud = (f"label: {labels[current_label_idx]}  "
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
            if idx < len(labels):
                current_label_idx = idx
                print(f"  label -> {labels[idx]}")
        elif key == ord('n'):
            if len(current_vertices) >= 3:
                polygons.append({
                    "label": labels[current_label_idx],
                    "vertices": [list(v) for v in current_vertices],
                })
                print(f"  saved polygon: {labels[current_label_idx]} ({len(current_vertices)} vertices)")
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
    out_path.write_text(json.dumps(
        {"labelset": args.labelset, "polygons": polygons}, indent=2))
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
    ph.add_argument("--coords", choices=["meters", "latlon"], default="meters",
                    help="world-coordinate input: arbitrary meters, or Google Earth "
                         "lat/lon projected to a local metric plane (default: meters)")
    ph.add_argument("--points", help="JSON file of pixel<->world correspondences; "
                                     "builds the homography non-interactively")
    ph.set_defaults(func=cmd_homography)

    pp = sub.add_parser("polygons", help="interactive polygon annotation")
    pp.add_argument("--video", required=True, help="path to source video")
    pp.add_argument("--labelset", choices=list(LABEL_SETS), default="playground",
                    help="scene polygon vocabulary (default: playground)")
    pp.set_defaults(func=cmd_polygons)

    return p.parse_args()


def main(args: argparse.Namespace) -> int:
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main(parse_args()) or 0)
