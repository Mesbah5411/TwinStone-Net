"""Score the Rania hospital once with every system. Writes results/external/<system>.csv.

Five fold networks (trained on FA and ME only) are averaged, exactly as for the locked TwinStone-Net result.
A finished file is never scored again.
"""
import json
import time

import numpy as np
import torch

import systems as S
from systems import D, T

FOLDER = S.OUT / "external"


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    t = D.load_table()
    ra = t[t.hospital == "RA"]
    todo = [s for s in S.ALL if s.ready() and not (FOLDER / f"{s.key}.csv").exists()]
    print("not trained yet:", [s.key for s in S.ALL if not s.ready()], flush=True)
    for same in S.by_input(todo):
        zz = S.score_five(same, ra)
        for s in same:
            write(s, zz[s.key], ra)


def write(s, zs, ra):
    f, st = FOLDER / f"{s.key}.csv", s.settings()         # settings: FA/ME held-out folds only
    out = ra[["file", "hospital", "patient_key", "group", "label"]].copy()
    for k, z in enumerate(zs):
        out[f"logit_fold{k}"] = st["a"] * z + st["b"]
    out["logit"] = st["a"] * np.mean(zs, 0) + st["b"]
    out["flag"] = (out.logit >= st["slice_cut"]).astype(int)
    out.to_csv(f, index=False)
    json.dump(st, open(FOLDER / f"{s.key}_settings.json", "w"), indent=1)
    with open(FOLDER / "access_log.csv", "a", encoding="utf-8") as g:
        g.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{s.key}\n")
    print(time.strftime("%H:%M"), s.key, "wrong", int((out.flag != out.label).sum()), "of", len(out), flush=True)


if __name__ == "__main__":
    main()
