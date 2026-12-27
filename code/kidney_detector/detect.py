"""Find the kidneys in new CT slices.
python detect.py <image folder> <output folder> [run folder]
Use the original, un-stretched slices. Writes pictures with boxes, and boxes.csv
with positions in pixels of the input image."""
import csv
import json
import sys
from pathlib import Path

import cv2

from common import HERE, IMGSZ, MAX_KIDNEYS, body_window, read_gray

if __name__ == "__main__":
    from ultralytics import YOLO
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    run = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / "runs" / "kidney_final"
    conf = json.loads((run / "settings.json").read_text())["conf"]
    model = YOLO(str(run / "weights" / "best.pt"))
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    none = 0
    with open(out / "boxes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "x0", "y0", "x1", "y1", "confidence"])
        for p in files:
            g = read_gray(p)
            x0, y0, x1, y1 = body_window(g)
            crop = cv2.cvtColor(g[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
            r = model.predict(crop, imgsz=IMGSZ, conf=conf, iou=0.5, max_det=MAX_KIDNEYS, verbose=False)[0]
            view = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            for (a, b, c, d), q in zip(r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist()):
                box = [round(a + x0), round(b + y0), round(c + x0), round(d + y0)]
                w.writerow([p.name, *box, round(q, 3)])
                cv2.rectangle(view, box[:2], box[2:], (0, 255, 0), 2)
            none += len(r.boxes) == 0
            cv2.imencode(".jpg", view)[1].tofile(str(out / f"{p.stem}_kidney.jpg"))
    print(f"{len(files)} images, {none} with no kidney found. Results: {out}")
