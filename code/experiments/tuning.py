"""Tuning of the two strongest standard networks on the development hospitals (ANALYSIS_PLAN.md, points 13 and 16).

  python tuning.py check     tests the recipes and the choice without a graphics card
  python tuning.py train     four further recipes for each network, five folds (finished folds are skipped)
  python tuning.py score     chooses by the held-out log-loss, then scores the chosen recipe on Rania and with inserted stones
  python tuning.py table     results/analysis/tuning.csv and tuning_compared.csv, from the saved predictions only
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

import analysis as A
import seeds as Q
import systems as S
from persons import person_of
from systems import B, HERE, T

RUNS = HERE / "runs_tuning"
OUT = S.OUT / "tuning"
NETS = ["resnet50_slice", "convnext_tiny_kidneys"]
RECIPES = {"first": {}, "rate_x0.3": dict(lr=3e-5, head_lr=1.5e-4), "rate_x3": dict(lr=3e-4, head_lr=1.5e-3), "epochs_12": dict(epochs=12), "epochs_48": dict(epochs=48)}
BASE = {s.key: s for s in S.ALL}


class Tuned(S.System):
    def __init__(self, key, recipe):
        b = BASE[key]
        super().__init__(f"{key}_seed42" if recipe == "first" else f"{key}_{recipe}", b.name, b.family, **b.o)
        self.base, self.recipe = key, recipe

    def folder(self, f):
        return (Q.RUNS if self.recipe == "first" else RUNS) / f"{self.key}_fold{f}"

    def load(self, f):
        net = B.Net(self.o["net"], False).to(T.DEV, memory_format=torch.channels_last)
        net.load_state_dict(torch.load(self.folder(f) / "model.pt", map_location="cpu", weights_only=True))
        return net.eval()

    def held(self):
        """Held-out errors and log-loss after the temperature fit."""
        h, st = self.held_out(), self.settings()
        y, z = h.label.to_numpy(), st["a"] * h.score.to_numpy() + st["b"]
        v = z >= st["slice_cut"]
        return dict(dev_FP=int((v & (y == 0)).sum()), dev_FN=int((~v & (y == 1)).sum()), dev_wrong=int((v != (y == 1)).sum()), dev_log_loss=float(T.log_loss(y, z).mean()))


def train():
    table, fold = Q.folds()
    for k in NETS:
        for r in list(RECIPES)[1:]:
            s = Tuned(k, r)
            for f in range(5):
                tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                assert not set(table.group.iloc[tr]) & set(table.group.iloc[va])
                old = dict(B.CFG)
                B.CFG.update(RECIPES[r])                      # baselines.fit reads the module settings
                try:
                    B.fit(s.o["net"], s.o["kind"], table, tr, va, s.folder(f))
                finally:
                    B.CFG.update(old)
                print(time.strftime("%H:%M"), "finished", s.folder(f).name, flush=True)
    print("TUNING FINISHED", flush=True)


def choose(k):
    s = [Tuned(k, r) for r in RECIPES]
    assert all(q.ready() for q in s), "train all recipes first"
    return min(s, key=lambda q: q.held()["dev_log_loss"])


def score():
    best = [choose(k) for k in NETS]
    print("chosen:", [q.recipe for q in best], flush=True)
    Q.score_these([q for q in best if q.recipe != "first"], OUT)          # the first recipe has been scored before


def table():
    rows, out = [], []
    m = pd.read_csv(S.OUT / "external/twinstone_l.csv")
    y, (code, w) = m.label.to_numpy(), A.draws(m.patient_key.map(person_of()).to_numpy())
    for k in NETS:
        best = choose(k)
        rows += [dict(key=k, recipe=r, chosen=r == best.recipe, **Tuned(k, r).held()) for r in RECIPES]
        place = Q.OUT if best.recipe == "first" else OUT
        d = pd.read_csv(place / "external" / f"{best.key}.csv")
        assert (d.file == m.file).all()
        point, boot, fp, fn = A.evaluate(y, d.flag, d.logit, code, w)
        _, main, _, _ = A.evaluate(y, m.flag, m.logit, code, w)
        lo, hi = A.interval(main["accuracy"] - boot["accuracy"])
        n = pd.read_csv(place / "detection_limit" / f"{best.key}.csv")
        n = n[n.inserted]
        found = n[n.part.eq("stone") & n.generator.eq("other")].groupby("size").flag.mean()
        out.append(dict(key=k, recipe=best.recipe, FP=fp, FN=fn, wrong=fp + fn, accuracy=point["accuracy"], F1=point["F1"], AUC=point["AUC"], difference=(m.flag == y).mean() - point["accuracy"], low=lo, high=hi,
                        p=A.swap_test((m.flag == y).to_numpy(), (d.flag == y).to_numpy(), code), false_alarms=n[n.part.eq("plain") & n.generator.eq("other")].flag.mean(),
                        **{f"other_{a}px": float(q) for a, q in found.items()}))
    r, q = pd.DataFrame(rows), pd.DataFrame(out)
    q["p_holm"] = A.holm(q.p)
    r.to_csv(A.OUT / "tuning.csv", index=False)
    q.to_csv(A.OUT / "tuning_compared.csv", index=False)
    print(r.round(4).to_string(), "\n", q.round(4).to_string())


def check():
    seen, real = [], B.fit
    B.fit = lambda name, kind, t, tr, va, folder: seen.append((folder.name, len(tr), len(va), B.CFG["lr"], B.CFG["head_lr"], B.CFG["epochs"], B.CFG["seed"]))
    before = json.dumps(T.CFG)
    try:
        train()
    finally:
        B.fit = real
    assert json.dumps(T.CFG) == before and len(seen) == len(set(q[0] for q in seen)) == 40
    print(pd.DataFrame(seen[::5]).to_string(header=False), "\nfirst recipe ready:", [Tuned(k, "first").ready() for k in NETS])


if __name__ == "__main__":
    dict(train=train, score=score, table=table, check=check)[sys.argv[1]]()
