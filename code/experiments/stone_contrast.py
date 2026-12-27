"""How bright were the inserted stones of the detection limit test, and does the result depend on it? Uses the saved answers, no network runs.

  python stone_contrast.py

The stones are made again with the same random numbers. Contrast = highest rise of a pixel against the same slice without the stone, in gray levels.
Writes results/analysis/limit_by_contrast.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import detection_limit as L
import systems as S

D = L.D
ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
BANDS = [(0, 60), (60, 90), (90, 120), (120, 256)]            # gray levels


def main():
    t = D.load_table()
    files = pd.read_csv(RES / "detection_limit/twinstone_l.csv").file.unique()
    t = t[t.file.isin(files)]
    assert len(t) == len(files) and (t.label == 0).all()
    rows = []
    for g in ("soft", "other"):
        for d in (2, 3, 4):
            x = L.Inserted(t, None, g, d, "stone", None)
            for i, f in enumerate(t.file):
                _, _, _, made = x.make(i)
                if made is not None:
                    rows.append((f, g, d, int((made[0].astype(int) - made[1].astype(int)).max())))
    c = pd.DataFrame(rows, columns=["file", "generator", "size", "contrast"])
    out = []
    for p in sorted((RES / "detection_limit").glob("*.csv")):
        q = pd.read_csv(p)
        q = q[q.part.eq("stone") & q.inserted.astype(str).eq("True")].merge(c, on=["file", "generator", "size"], validate="one_to_one")
        for (g, d), v in q.groupby(["generator", "size"]):
            out.append(dict(key=p.stem, generator=g, size=d, low="all", high="all", n=len(v), found=v.flag.mean(), median_contrast=v.contrast.median(),
                            p10=v.contrast.quantile(.1), p90=v.contrast.quantile(.9)))
            for a, b in BANDS:
                w = v[(v.contrast >= a) & (v.contrast < b)]
                if len(w):
                    out.append(dict(key=p.stem, generator=g, size=d, low=a, high=b, n=len(w), found=w.flag.mean(), median_contrast=w.contrast.median()))
    o = pd.DataFrame(out)
    o.to_csv(RES / "analysis/limit_by_contrast.csv", index=False)
    print(o[o.key.isin(["twinstone_l", "twinstone_l_no_twins", "convnext_tiny_kidneys", "efficientnet_v2_s_slice", "swin_t_slice"])].round(3).to_string())


if __name__ == "__main__":
    main()
