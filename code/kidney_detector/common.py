"""Shared helpers: paths, body crop, label files and box matching."""
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SPLITS = ("train", "val", "test")
IMGSZ = 640
MAX_KIDNEYS = 2


def read_gray(path):
    """imread that also works for paths with non-English characters."""
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise ValueError(f"cannot read {path}")
    return im


def body_window(gray, pad=0.03):
    """Box (x0, y0, x1, y1) around the largest bright region, i.e. the body.
    Cuts away the black border, the table and any text printed at the edges, and
    makes the body fill the picture for all three hospitals."""
    h, w = gray.shape
    k = max(3, round(max(h, w) / 250) | 1)
    mask = (cv2.GaussianBlur(gray, (k, k), 0) > 22).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return 0, 0, w, h
    x, y, bw, bh = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])), :4]
    if bw * bh < 0.05 * w * h:
        return 0, 0, w, h
    p = round(pad * max(bw, bh))
    return max(0, int(x) - p), max(0, int(y) - p), min(w, int(x + bw) + p), min(h, int(y + bh) + p)


def read_boxes(path, w, h):
    """YOLO label file -> list of pixel boxes [x0, y0, x1, y1]."""
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            _, cx, cy, bw, bh = map(float, line.split()[:5])
            out.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return out


def write_boxes(path, boxes, w, h):
    lines = [f"0 {(a + c) / 2 / w:.6f} {(b + d) / 2 / h:.6f} {(c - a) / w:.6f} {(d - b) / h:.6f}"
             for a, b, c, d in boxes]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def load_review():
    f = HERE / "review.json"
    return json.loads(f.read_text()) if f.exists() else {}


def checked_images(split):
    """Images of this split that a person has checked and saved."""
    done = load_review()
    return [p for p in sorted((HERE / "images" / split).glob("*.jpg"))
            if f"{split}/{p.stem}" in done and (HERE / "labels" / split / f"{p.stem}.txt").exists()]


def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def score(predictions, truths, conf, thr=0.5):
    """predictions: per image [(box, confidence)], truths: per image [box].
    One prediction can match one kidney only."""
    tp = fp = fn = complete = with_kidney = 0
    for preds, gts in zip(predictions, truths):
        keep = sorted((p for p in preds if p[1] >= conf), key=lambda p: -p[1])[:MAX_KIDNEYS]
        free = list(gts)
        hit = 0
        for box, _ in keep:
            best = max(free, key=lambda g: iou(box, g), default=None)
            if best is not None and iou(box, best) >= thr:
                free.remove(best)
                hit += 1
        tp += hit
        fp += len(keep) - hit
        fn += len(gts) - hit
        with_kidney += bool(gts)
        complete += bool(gts) and hit == len(gts)
    return dict(images=len(truths), kidneys=tp + fn, found=tp, missed=fn, false_boxes=fp,
                recall=tp / max(1, tp + fn), precision=tp / max(1, tp + fp),
                slices_with_every_kidney_found=complete / max(1, with_kidney))


def predict(model, images, conf=0.01):
    """Raw detections for already body-cropped image files."""
    out = []
    for p in images:
        r = model.predict(str(p), imgsz=IMGSZ, conf=conf, iou=0.5, max_det=10, verbose=False)[0]
        out.append(list(zip(r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist())))
    return out


def truths(images):
    out = []
    for p in images:
        h, w = read_gray(p).shape
        out.append(read_boxes(HERE / "labels" / p.parent.name / f"{p.stem}.txt", w, h))
    return out
