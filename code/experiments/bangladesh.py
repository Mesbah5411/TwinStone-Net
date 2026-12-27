"""Second outside set: Bangladesh kidney CT (Islam et al. 2022). See ANALYSIS_PLAN.md, point 7.

  python bangladesh.py cache     choose axial images, rescale, find kidneys, cut windows (no stone network is run)
  python bangladesh.py score     every trained system once
"""
import hashlib
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import systems as S
from systems import B, D, T

SRC = Path(os.environ.get("BANGLADESH_CT", r"CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone"))
CACHE = S.HERE / "cache_bangladesh"
FOLDER = S.OUT / "bangladesh"
BODY_WIDTH = 677                                             # median of the FA/ME slices, original pixels


def images():
    rows, seen = [], set()
    for lab in ("Stone", "Normal"):
        for p in sorted((SRC / lab).glob("*.jpg"), key=lambda q: int(re.findall(r"\((\d+)\)", q.name)[-1])):
            h = hashlib.md5(p.read_bytes()).hexdigest()
            copy = h in seen
            seen.add(h)
            g = D.read_gray(p)
            x0, y0, x1, y1 = D.body_window(g)
            rows.append(dict(file=p.name, path=str(p), label=int(lab == "Stone"), copy=copy, width=x1 - x0, height=y1 - y0,
                             axial=(x1 - x0) > 1.1 * (y1 - y0)))
    return pd.DataFrame(rows)


def cache():
    import json
    from ultralytics import YOLO
    sys.path.insert(0, str(S.HERE.parent / "kidney_detector"))
    from crop_all import both_sides, detect
    if (CACHE / "slices.csv").exists():
        return
    CACHE.mkdir(exist_ok=True)
    a = images()
    print(a.groupby("label").agg(images=("file", "size"), copies=("copy", "sum"), axial=("axial", "sum")).to_string())
    t = a[a.axial & ~a["copy"]].reset_index(drop=True)
    print("used:", t.label.value_counts().to_dict())
    run = S.HERE.parent / "kidney_detector/runs/kidney_final"
    m, conf = YOLO(str(run / "weights/best.pt")), json.loads((run / "settings.json").read_text())["conf"]
    pics = CACHE / "rescaled"
    pics.mkdir(exist_ok=True)
    rows = []
    for i, r in enumerate(t.itertuples()):
        g = D.read_gray(r.path)
        x0, _, x1, _ = D.body_window(g)
        f = BODY_WIDTH / (x1 - x0)
        g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
        q = pics / f"{'S' if r.label else 'N'}{i:05d}.png"
        cv2.imwrite(str(q), g)
        x0, y0, x1, y1 = D.body_window(g)
        found = detect(m, [g[y0:y1, x0:x1]], conf)[0]
        row = dict(path=str(q), file=q.name, source=r.file, hospital="BD", patient_key=f"BD:{i}", group=f"BD:{i}", label=r.label, scale=f,
                   kidneys_found=len(found), both_sides=bool(both_sides(found, x1 - x0)))
        for n in (1, 2):
            bx = found[n - 1][0] if n <= len(found) else [np.nan] * 4
            row.update({f"k{n}_{k}": np.round(v + o, 1) for k, v, o in zip(("x0", "y0", "x1", "y1"), bx, (x0, y0, x0, y0))})
        rows.append(row)
    t = pd.DataFrame(rows)
    build, D.build_table, old, D.CACHE = D.build_table, (lambda: t), D.CACHE, CACHE
    D.build_cache()
    D.build_table, D.CACHE = build, old
    np.save(CACHE / "slices_448.npy", np.stack([B.whole(D.read_gray(p)) for p in t.path]))
    print("two kidneys, one on each side:", t.groupby("label").both_sides.mean().round(3).to_dict())


def score():
    FOLDER.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(CACHE / "slices.csv")
    old, D.CACHE = D.CACHE, CACHE
    body = np.load(CACHE / "slices_448.npy", mmap_mode="r")
    todo = [s for s in S.ALL if s.ready() and not (FOLDER / f"{s.key}.csv").exists()]
    for same in S.by_input(todo):
        zz = S.score_five(same, t, pictures=body)
        for s in same:
            write(s, zz[s.key], t)
    D.CACHE = old


def write(s, zs, t):
    f, st = FOLDER / f"{s.key}.csv", s.settings()
    out = t[["file", "source", "label", "kidneys_found", "both_sides"]].copy()
    for k, z in enumerate(zs):
        out[f"logit_fold{k}"] = st["a"] * z + st["b"]
    out["logit"] = st["a"] * np.mean(zs, 0) + st["b"]
    out["flag"] = (out.logit >= st["slice_cut"]).astype(int)
    out.to_csv(f, index=False)
    with open(FOLDER / "access_log.csv", "a", encoding="utf-8") as g:
        g.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{s.key}\n")
    print(time.strftime("%H:%M"), s.key, "sensitivity", round(out[out.label == 1].flag.mean(), 4), "false alarms", round(out[out.label == 0].flag.mean(), 4), flush=True)


if __name__ == "__main__":
    {"cache": cache, "score": score}[sys.argv[1]]()
