"""Run the final detector on every original slice and save kidney crops.
python crop_all.py      (originals are only read, never changed)

One crop per slice, holding BOTH kidneys, because the stone label belongs to the
slice, not to one kidney. If two kidneys are not found, one on each side of the
body, the whole body picture is kept so that a stone cannot be cut away.
The margin is chosen on validation boxes only."""
import csv
import json
import os
from collections import Counter
from pathlib import Path

import cv2

from common import HERE, IMGSZ, MAX_KIDNEYS, body_window, checked_images, read_gray, truths

ORIGINALS = Path(os.environ.get("KIDNEY_ORIGINALS", r"Original"))
DATASET = HERE.parent
OUT = HERE / "whole_dataset"


def detect(model, crops, conf):
    """One picture at a time, exactly as in test_ra.py (batches pad pictures differently)."""
    out = []
    for c in crops:
        r = model.predict(cv2.cvtColor(c, cv2.COLOR_GRAY2BGR), imgsz=IMGSZ, conf=conf, iou=0.5,
                          max_det=MAX_KIDNEYS, verbose=False)[0]
        out.append(list(zip(r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist())))
    return out


def both_sides(boxes, w):
    c = [(b[0] + b[2]) / 2 for b, _ in boxes]
    return len(c) == 2 and min(c) < w / 2 < max(c)


def crop_window(boxes, w, h, margin):
    """Rectangle around both kidneys; margin is a share of the larger kidney side."""
    m = margin * max(max(b[2] - b[0], b[3] - b[1]) for b, _ in boxes)
    return (max(0, int(min(b[0] for b, _ in boxes) - m)), max(0, int(min(b[1] for b, _ in boxes) - m)),
            min(w, round(max(b[2] for b, _ in boxes) + m)), min(h, round(max(b[3] for b, _ in boxes) + m)))


def choose_margin(model, conf):
    images = checked_images("val")
    grays = [read_gray(p) for p in images]
    found = [detect(model, [g], conf)[0] for g in grays]
    margin = 0.0
    while margin < 1:
        ok = True
        for g, boxes, gts in zip(grays, found, truths(images)):
            h, w = g.shape
            if both_sides(boxes, w):
                x0, y0, x1, y1 = crop_window(boxes, w, h, margin)
                ok &= all(b[0] >= x0 - 1 and b[1] >= y0 - 1 and b[2] <= x1 + 1 and b[3] <= y1 + 1 for b in gts)
        if ok:
            break
        margin = round(margin + 0.05, 2)
    return max(0.25, margin + 0.10), margin     # extra room for a hospital the model has not seen


def main():
    from ultralytics import YOLO
    run = HERE / "runs" / "kidney_final"
    conf = json.loads((run / "settings.json").read_text())["conf"]
    model = YOLO(str(run / "weights" / "best.pt"))
    margin, needed = choose_margin(model, conf)
    print(f"margin needed on validation {needed:.2f}, used {margin:.2f}, confidence {conf}")

    split = {f.name.split("_")[0]: s for s in ("Train", "Validation", "Test_RA") for f in (DATASET / s).glob("*/*.jpg")}
    files = sorted(ORIGINALS.glob("*/*.jpg"))
    rows, count = [], Counter()
    for i in range(0, len(files), 32):
        part = files[i:i + 32]
        grays = [read_gray(p) for p in part]
        wins = [body_window(g) for g in grays]
        bodies = [g[b:d, a:c] for g, (a, b, c, d) in zip(grays, wins)]
        for p, win, body, boxes in zip(part, wins, bodies, detect(model, bodies, conf)):
            pid, hosp, _, lab, _ = p.stem.split("_")
            h, w = body.shape
            use = both_sides(boxes, w)
            x0, y0, x1, y1 = crop_window(boxes, w, h, margin) if use else (0, 0, w, h)
            rel = Path(split[pid]) / ("Stone" if lab == "S" else "Non_Stone") / p.name
            for sub in ("crops", "with_boxes"):
                (OUT / sub / rel).parent.mkdir(parents=True, exist_ok=True)
            cv2.imencode(".jpg", body[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 97])[1].tofile(str(OUT / "crops" / rel))
            view = cv2.cvtColor(body, cv2.COLOR_GRAY2BGR)
            for b, q in boxes:
                cv2.rectangle(view, (round(b[0]), round(b[1])), (round(b[2]), round(b[3])), (0, 80, 255), 2)
                cv2.putText(view, f"{q:.2f}", (round(b[0]) + 3, round(b[3]) - 5), 0, 0.5, (0, 80, 255), 1)
            if use:
                cv2.rectangle(view, (x0, y0), (x1 - 1, y1 - 1), (255, 200, 0), 1)
            cv2.imencode(".jpg", view)[1].tofile(str(OUT / "with_boxes" / rel))
            row = dict(file=p.name, split=split[pid], hospital=hosp, patient_id=pid, label=lab, kidneys_found=len(boxes),
                       crop="kidneys" if use else "whole body",
                       crop_x0=win[0] + x0, crop_y0=win[1] + y0, crop_x1=win[0] + x1, crop_y1=win[1] + y1)
            for n in range(2):
                b, q = boxes[n] if n < len(boxes) else ([None] * 4, None)
                row.update({f"k{n + 1}_{k}": None if v is None else round(v + o, 1)
                            for k, v, o in zip(("x0", "y0", "x1", "y1"), b, (win[0], win[1]) * 2)})
                row[f"k{n + 1}_confidence"] = None if q is None else round(q, 3)
            rows.append(row)
            count[(hosp, len(boxes), row["crop"])] += 1
    with open(OUT / "kidneys.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "slices")
    for k in sorted(count):
        print(*k, count[k])


if __name__ == "__main__":
    main()
