"""The repeated training of size l (learning_curves.py) on the outside hospital. Scores saved weights, trains nothing.

  python repeat.py      writes results/external/twinstone_l_repeat.csv and results/analysis/repeat.json

Same code, folds, settings and seed as the released networks. The calculations on the graphics card are not exactly
reproducible, so the weights differ slightly. This measures how far the result can be reproduced, not how it changes with the seed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "twinstone_net"))
import data as D                                                            # noqa: E402
import train as T                                                           # noqa: E402

RESULTS = HERE.parent.parent / "results"


def count(flag, d):
    flag, y = np.asarray(flag).astype(int), d.label.to_numpy()
    return dict(FP=int(((flag == 1) & (y == 0)).sum()), FN=int(((flag == 0) & (y == 1)).sum()), wrong=int((flag != y).sum()), n=len(y), accuracy=float((flag == y).mean()))


def main():
    k, released = T.locked(), pd.read_csv(T.RUNS / "Rania_predictions.csv")
    held = pd.concat([pd.read_csv(HERE / f"runs_curves/l_full_fold{f}/held_out.csv") for f in range(5)], ignore_index=True)
    own = T.settings_from(held)                                             # by the rule used for every system
    t = D.load_table()
    before, T.RUNS = T.RUNS, HERE                                           # only the folder of the weights changes
    try:
        d = T.average_of_folds("runs_curves", t[t.hospital == "RA"], k["size"], own, k["cfg"]).reset_index(drop=True)
    finally:
        T.RUNS = before
    assert list(d.file) == list(released.file)
    raw = (d.logit - own["b"]) / own["a"]
    locked = k["settings"]
    from sklearn.metrics import roc_auc_score
    out = dict(own_settings=count(d.flag, d), released_settings=count(locked["a"] * raw + locked["b"] >= locked["slice_cut"], d), released=count(released.flag, released),
               same_answers=int((d.flag == released.flag).sum()), AUC=float(roc_auc_score(d.label, d.logit)),
               single_wrong=[int(((d[f"logit_fold{f}"] >= own["slice_cut"]) != (d.label == 1)).sum()) for f in range(5)])
    d.drop(columns="path").to_csv(RESULTS / "external/twinstone_l_repeat.csv", index=False)
    (RESULTS / "analysis/repeat.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
