"""Three random seeds on folds that keep every person together (ANALYSIS_PLAN.md, points 15 and 18).

  python seeds.py try          one very short run of each kind, to test the script
  python seeds.py train 0 1    steps 0 and 1 of the plan, 2 is the last one (finished folds are skipped)
  python seeds.py everyone     five folds of persons over all three hospitals
  python seeds.py score        Rania and inserted stones, for every system and seed that is trained
  python seeds.py table        results/analysis/seeds.csv and seeds_compared.csv, from the saved predictions only

The released weights are only read.
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

import analysis as A
import detection_limit as L
import external as E
import systems as S
from persons import person_of
from systems import B, D, HERE, T

RUNS = HERE / "runs_persons"
OUT = S.OUT / "seeds"
FULL = "twinstone_l"
KEYS = [FULL, "twinstone_l_no_twins", "resnet50_slice", "convnext_tiny_kidneys", "twinstone_l_no_enlarging", "twinstone_l_mean_pooling"]
STEPS = [KEYS[:2], KEYS[2:4], KEYS[4:]]                       # order of training, fixed in the plan
SEEDS = (42, 43, 44)
BASE = {s.key: s for s in S.ALL}


def folds(everyone=False):
    """Slices with their person group, and five folds of person groups (the function and seed of the first folds)."""
    t = D.load_table()
    t["group"] = t.patient_key.map(person_of())
    assert t.group.notna().all()
    if not everyone:
        t = t[t.hospital != "RA"]
    return t, D.grouped_folds(t, 5, 42)


class Seeded(S.System):
    """The same system, trained with another seed."""

    def __init__(self, key, seed):
        b = BASE[key]
        super().__init__(f"{key}_seed{seed}", b.name, b.family, **b.o)
        self.base, self.seed = key, seed

    def folder(self, f):
        return RUNS / f"{self.key}_fold{f}"

    def load(self, f):
        if self.family == "twinstone":
            return super().load(f)
        net = B.Net(self.o["net"], False).to(T.DEV, memory_format=torch.channels_last)
        net.load_state_dict(torch.load(self.folder(f) / "model.pt", map_location="cpu", weights_only=True))
        return net.eval()


def fit(s, table, tr, va, folder, short):
    cfg = dict(T.CFG, seed=s.seed, **short)
    if s.family == "twinstone":
        T.fit(table, tr, va, s.o["size"], s.o["variant"], folder, cfg)
    else:
        old = dict(B.CFG)
        B.CFG.update(cfg)                                     # baselines.fit reads the module settings
        try:
            B.fit(s.o["net"], s.o["kind"], table, tr, va, folder)
        finally:
            B.CFG.update(old)


def one_fold(s, table, fold, f, folder, recipe={}):
    tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
    assert not set(table.group.iloc[tr]) & set(table.group.iloc[va])
    fit(s, table, tr, va, folder, recipe)
    print(time.strftime("%H:%M"), "finished", folder.name, flush=True)


def train(steps):
    table, fold = folds()
    assert set(table.hospital) == {"FA", "ME"} and T.CFG["seed"] == 42
    for n in steps:
        for seed in SEEDS:
            for k in STEPS[n]:
                for f in range(5):
                    s = Seeded(k, seed)
                    one_fold(s, table, fold, f, s.folder(f))
        print("STEP FINISHED", n, STEPS[n], flush=True)


def trial():
    table, fold = folds()
    for k in (FULL, "resnet50_slice"):
        one_fold(Seeded(k, 43), table, fold, 3, RUNS / "try" / k, dict(epochs=1, per_epoch=96))
    assert T.CFG["seed"] == 42 and T.CFG["epochs"] == 24


def everyone():
    table, fold = folds(True)
    s = Seeded(FULL, 42)
    for f in range(5):
        one_fold(s, table, fold, f, RUNS / f"all_hospitals_fold{f}")
    h = pd.concat([pd.read_csv(RUNS / f"all_hospitals_fold{f}/held_out.csv") for f in range(5)])
    v = (h.score >= 0).astype(int)                            # plain cut-off at 0.5, as for the first run
    p, _, fp, fn = A.evaluate(h.label, v, h.score, np.zeros(len(h), int), np.ones((1, 1)))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(n=len(h), FP=fp, FN=fn, **p)]).to_csv(OUT / "all_hospitals.csv", index=False)
    print("ALL HOSPITALS FINISHED", fp, fn, p, flush=True)


def trained():
    return [s for s in [Seeded(k, q) for k in KEYS for q in SEEDS] if s.ready()]


def score_these(systems, out):
    """External scoring and inserted stones with the unchanged scripts, but with the folds of persons."""
    t, fold = folds()
    for s in systems:                                         # each network may only score people it has never seen
        for f in range(5):
            assert set(pd.read_csv(s.folder(f) / "held_out.csv").file) == set(t.file[fold == f]), (s.key, f)
    out.mkdir(parents=True, exist_ok=True)
    before, L.FOLDER, E.FOLDER = (S.ALL, T.dev_table), out / "detection_limit", out / "external"
    try:
        S.ALL, T.dev_table = systems, folds
        print("scored now:", [s.key for s in S.ALL], flush=True)
        E.main()
        L.score()
    finally:
        S.ALL, T.dev_table = before


def score():
    score_these(trained(), OUT)


def table():
    code = w = y = None
    rows, right = [], {}
    person = person_of()
    for k in KEYS:
        for s in [q for q in trained() if q.base == k]:
            seed = s.seed
            f, g = OUT / "external" / f"{s.key}.csv", OUT / "detection_limit" / f"{s.key}.csv"
            if not (f.exists() and g.exists()):
                continue
            d, h, st = pd.read_csv(f), s.held_out(), s.settings()
            if y is None:
                (code, w), y, files = A.draws(d.patient_key.map(person).to_numpy()), d.label.to_numpy(), d.file.to_numpy()
            assert (d.file.to_numpy() == files).all()
            point, _, fp, fn = A.evaluate(y, d.flag, d.logit, code, w[:1])
            v = (st["a"] * h.score + st["b"] >= st["slice_cut"]).astype(int)
            p = T.patient_table(d)
            pf = p.score >= st["patient_cut"]
            n = pd.read_csv(g)
            n = n[n.inserted]
            found = n[n.part.eq("stone")].groupby(["generator", "size"]).flag.mean()
            plain = n[n.part.eq("plain") & n.generator.eq("other")].flag.mean()
            rows.append(dict(key=k, seed=seed, FP=fp, FN=fn, wrong=fp + fn, accuracy=point["accuracy"], F1=point["F1"], AUC=point["AUC"], dev_FP=int(((v == 1) & (h.label == 0)).sum()),
                             dev_FN=int(((v == 0) & (h.label == 1)).sum()), dev_wrong=int((v != h.label).sum()), patient_wrong=int((pf != (p.label == 1)).sum()), false_alarms=plain,
                             **{f"{a}_{b}px": float(q) for (a, b), q in found.items()}))
            right.setdefault(k, []).append((d.flag.to_numpy() == y).astype(int))
    r = pd.DataFrame(rows)
    r.to_csv(A.OUT / "seeds.csv", index=False)
    print(r.round(4).to_string())
    out = []
    full = np.array(right[FULL])
    for k in KEYS[1:]:
        if len(right.get(k, [])) != len(full) or len(full) != len(SEEDS):
            continue
        d = np.bincount(code, (full.sum(0) - np.sum(right[k], 0)))        # right answers of all seeds together, per linked group
        n = np.bincount(code)
        boot = (w @ d) / (w @ n) / len(full)
        lo, hi = A.interval(boot)
        e = d[d != 0]
        t = (np.random.default_rng(0).integers(0, 2, (A.SWAPS, len(e))) * 2 - 1) @ e
        out.append(dict(key=k, difference=d.sum() / len(y) / len(full), low=lo, high=hi, p=(1 + (np.abs(t) >= abs(d.sum())).sum()) / (1 + A.SWAPS)))
    if len(out) == len(KEYS) - 1:
        q = pd.DataFrame(out)
        q["p_holm"] = A.holm(q.p)
        q.to_csv(A.OUT / "seeds_compared.csv", index=False)
        print(q.round(4).to_string())
    elif out:
        print("not final, comparisons are still missing\n", pd.DataFrame(out).round(4).to_string())


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "train":
        train([int(n) for n in sys.argv[2:]] or range(3))
    else:
        {"try": trial, "everyone": everyone, "score": score, "table": table}[what]()
