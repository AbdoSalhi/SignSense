"""Configuration and geometry without ML dependencies."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def load_config(path=None):
    path = Path(path or ROOT / "config.json").resolve()
    cfg = read_json(path)
    for key in ("detector", "classifier"):
        cfg[key] = str((path.parent / cfg[key]).resolve())
    for key in ("detector_threshold", "classifier_threshold", "margin_threshold", "smoothing", "track_iou"):
        if not 0 <= cfg[key] <= 1:
            raise ValueError(f"{key} must be between 0 and 1")
    if cfg["language"] not in ("en", "fr"):
        raise ValueError("language must be en or fr")
    return cfg


def descriptions():
    rows = read_json(ROOT / "signsense" / "classes.json")
    if [r["id"] for r in rows] != list(range(43)):
        raise ValueError("Class IDs must be exactly 0..42 in official order")
    return rows


def clip_box(box, width, height):
    if width <= 0 or height <= 0 or len(box) != 4 or not all(math.isfinite(x) for x in box):
        return None
    x1, y1, x2, y2 = box
    x1, y1 = max(0, math.floor(x1)), max(0, math.floor(y1))
    x2, y2 = min(width, math.ceil(x2)), min(height, math.ceil(y2))
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = max(0, a[2]-a[0]) * max(0, a[3]-a[1]) + max(0, b[2]-b[0]) * max(0, b[3]-b[1]) - inter
    return inter / union if union else 0.0


def yolo_box(box, width, height):
    """GTSDB right/bottom pixel indices are inclusive; YOLO uses edge coordinates."""
    x1, y1, x2, y2 = map(int, box)
    if not (0 <= x1 <= x2 < width and 0 <= y1 <= y2 < height):
        raise ValueError(f"Invalid annotated box {box} for {width}x{height}")
    return ((x1+x2+1)/2/width, (y1+y2+1)/2/height, (x2-x1+1)/width, (y2-y1+1)/height)


def from_yolo(box, width, height):
    cx, cy, w, h = box
    return ((cx-w/2)*width, (cy-h/2)*height, (cx+w/2)*width, (cy+h/2)*height)
