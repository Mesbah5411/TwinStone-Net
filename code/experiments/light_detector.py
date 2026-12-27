"""Light configuration: the nano kidney detector, trained on the same person-checked boxes with the same settings.

  python light_detector.py train      YOLO11n, settings of kidney_detector/train.py (loader threads instead of worker processes)
  python light_detector.py boxes      run it on all slices, cut new kidney windows into cache_nano/
  python light_detector.py test       RA test boxes: size s (YOLO11s) and nano, same matching rule
  python light_detector.py external   every system that looks at kidney windows, on Rania, with the windows of the nano detector
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KD = HERE.parent / "kidney_detector"
sys.path.insert(0, str(KD))
from common import IMGSZ, checked_images, predict, score, truths           # noqa: E402

RUN = HERE / "runs_detector" / "kidney_nano"
CACHE = HERE / "cache_nano"


def train():
    from ultralytics import YOLO
    images = {s: checked_images(s) for s in ("train", "val")}
    assert not {p.stem.split("_")[0] for p in images["train"]} & {p.stem.split("_")[0] for p in images["val"]}
    assert not any("_RA_" in p.name for v in images.values() for p in v)
    print({s: len(v) for s, v in images.items()})
    pr = RUN.parent
    pr.mkdir(parents=True, exist_ok=True)
    for s, v in images.items():
        (pr / f"{s}.txt").write_text("\n".join(p.as_posix() for p in v), encoding="utf-8")
    (pr / "data.yaml").write_text(f"path: {pr.as_posix()}\ntrain: train.txt\nval: val.txt\nnames:\n  0: kidney\n", encoding="utf-8")
    m = YOLO(str(HERE / "yolo11n.pt"))
    m.train(data=str(pr / "data.yaml"), imgsz=IMGSZ, epochs=150, patience=40, batch=16, workers=0, seed=0, degrees=10, flipud=0.0, fliplr=0.5,
            scale=0.4, translate=0.1, hsv_h=0.0, hsv_s=0.0, hsv_v=0.2, mosaic=0.5, close_mosaic=20, project=str(pr), name=RUN.name, exist_ok=True)
    best = YOLO(str(RUN / "weights/best.pt"))
    p, g = predict(best, images["val"]), truths(images["val"])
    options = [(c / 100, score(p, g, c / 100)) for c in range(5, 95, 5)]
    conf, r = max(options, key=lambda o: (o[1]["found"], -o[1]["false_boxes"], o[0]))      # validation boxes only
    (RUN / "settings.json").write_text(json.dumps(dict(conf=conf, imgsz=IMGSZ, validation=r), indent=1))
    print("confidence", conf, r)


def detectors():
    from ultralytics import YOLO
    for name, run in (("YOLO11s", KD / "runs/kidney_final"), ("YOLO11n", RUN)):
        yield name, YOLO(str(run / "weights/best.pt")), json.loads((run / "settings.json").read_text())["conf"]


def test():
    images = checked_images("test")
    g, rows = truths(images), []
    for name, m, conf in detectors():
        rows.append(dict(detector=name, conf=conf, params=sum(p.numel() for p in m.model.parameters()), **score(predict(m, images), g, conf)))
    r = pd.DataFrame(rows)
    out = HERE.parent.parent / "results"
    out.mkdir(exist_ok=True)
    r.to_csv(out / "detector_RA_boxes.csv", index=False)
    print(r.to_string())


def boxes():
    """Same steps as kidney_detector/crop_all.py and twinstone_net/data.build_cache, with the nano detector."""
    from crop_all import both_sides, detect
    import systems as S
    D = S.D
    if (CACHE / "slices.csv").exists():
        return
    CACHE.mkdir(exist_ok=True)
    m, conf = [(q, c) for n, q, c in detectors() if n == "YOLO11n"][0]
    t = D.load_table()
    for i, p in enumerate(t.path):
        g = D.read_gray(p)
        a, b, c, d = D.body_window(g)
        found = detect(m, [g[b:d, a:c]], conf)[0]
        t.loc[i, "both_sides"] = bool(both_sides(found, c - a))
        t.loc[i, "kidneys_found"] = len(found)
        for n in (1, 2):
            bx = found[n - 1][0] if n <= len(found) else [np.nan] * 4
            for k, v, o in zip(("x0", "y0", "x1", "y1"), bx, (a, b, a, b)):
                t.loc[i, f"k{n}_{k}"] = np.round(v + o, 1)
    build, D.build_table, old, D.CACHE = D.build_table, (lambda: t.drop(columns=["box_source_side0", "box_source_side1"])), D.CACHE, CACHE
    D.build_cache()
    D.build_table, D.CACHE = build, old
    print("nano windows ready;", (t.kidneys_found == 2).mean().round(4), "of slices with two kidneys found")


def external():
    import systems as S
    D = S.D
    old = D.CACHE
    t = D.load_table()
    ra = t[t.hospital == "RA"]
    D.CACHE = CACHE
    assert (pd.read_csv(CACHE / "slices.csv").file == t.file).all()
    name = lambda s: S.OUT / "external" / f"{s.key}_nano_boxes.csv"
    todo = [s for s in S.TWIN + [q for q in S.STANDARD if q.windows] if s.ready() and not name(s).exists()]
    zz = S.score_five(todo, ra) if todo else {}
    for s in todo:
        st, zs, f = s.settings(), zz[s.key], name(s)          # settings unchanged: they were fitted with the size-s detector
        out = ra[["file", "hospital", "patient_key", "group", "label"]].copy()
        for k, z in enumerate(zs):
            out[f"logit_fold{k}"] = st["a"] * z + st["b"]
        out["logit"] = st["a"] * np.mean(zs, 0) + st["b"]
        out["flag"] = (out.logit >= st["slice_cut"]).astype(int)
        out.to_csv(f, index=False)
        print(s.key, "with nano boxes: wrong", int((out.flag != out.label).sum()), flush=True)
    D.CACHE = old


if __name__ == "__main__":
    {"train": train, "boxes": boxes, "test": test, "external": external}[sys.argv[1]]()
