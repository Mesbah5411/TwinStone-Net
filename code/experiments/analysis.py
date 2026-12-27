"""All statistics of the paper, from the saved prediction files only (no network is run).

  python analysis.py          uses whatever is finished; writes results/analysis/*.csv

Intervals: 2,000 draws of linked patient groups, seed 0 (the same draws for every system, and the same as in
twinstone_net/evaluate.py). P values: 10,000 random swaps of two systems' answers per linked patient group, two-sided,
Holm correction over the 12 standard networks. Rules fixed in ANALYSIS_PLAN.md, point 8.
"""
import json

import numpy as np
import pandas as pd

import systems as S
from persons import person_of
from systems import T

OUT = S.OUT / "analysis"
MAIN = "twinstone_l"
REPS, SWAPS = 2000, 10000
STATS = ["accuracy", "sensitivity", "specificity", "precision", "F1", "AUC"]


def draws(groups):
    """Codes 0..n-1 of the linked groups, and how often each group is drawn in each of the 2,000 repetitions."""
    names, code = np.unique(groups, return_inverse=True)
    rng, n = np.random.default_rng(0), len(names)
    return code, np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(REPS)])


def rates(tp, fp, fn, tn):
    tp, fp, fn, tn = (np.asarray(v, float) for v in (tp, fp, fn, tn))
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(accuracy=(tp + tn) / (tp + fp + fn + tn), sensitivity=tp / (tp + fn), specificity=tn / (tn + fp), precision=tp / (tp + fp),
                    F1=2 * tp / (2 * tp + fp + fn))


def auc(y, z, w):
    """Weighted area under the ROC curve, ties count one half. w: [draws, n]."""
    o = np.argsort(z, kind="mergesort")
    y, z, w = y[o], z[o], np.atleast_2d(w)[:, o].astype(float)
    start = np.flatnonzero(np.r_[True, z[1:] != z[:-1]])
    p, n = np.add.reduceat(w * y, start, 1), np.add.reduceat(w * (1 - y), start, 1)
    below = np.cumsum(n, 1) - n
    return (p * (below + n / 2)).sum(1) / (p.sum(1) * n.sum(1))


def evaluate(y, flag, z, code, w):
    """Point values and all bootstrap draws of every statistic."""
    y, flag, z = np.asarray(y, int), np.asarray(flag, int), np.asarray(z, float)
    cells = [y & flag, (1 - y) & flag, y & (1 - flag), (1 - y) & (1 - flag)]
    point = rates(*(c.sum() for c in cells))
    point["AUC"] = float(auc(y, z, np.ones(len(y)))[0])
    boot = rates(*(w @ np.bincount(code, c, minlength=w.shape[1]) for c in cells))
    boot["AUC"] = auc(y, z, w[:, code])
    return {k: float(v) for k, v in point.items()}, boot, int(cells[1].sum()), int(cells[2].sum())


def interval(v):
    return np.nanpercentile(v, [2.5, 97.5])


def swap_test(right_a, right_b, code):
    """Two-sided P value for the difference in the number of right answers."""
    d = np.bincount(code, right_a.astype(int) - right_b.astype(int))
    d = d[d != 0]
    rng = np.random.default_rng(0)
    r = (rng.integers(0, 2, (SWAPS, len(d))) * 2 - 1) @ d
    return (1 + (np.abs(r) >= abs(d.sum())).sum()) / (1 + SWAPS)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    out = np.empty(len(p))
    out[o] = q
    return out


def calibration(y, z, bins=10):
    p = 1 / (1 + np.exp(-z))
    b = np.minimum((p * bins).astype(int), bins - 1)
    ece = sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any())
    return dict(brier=float(np.mean((p - y) ** 2)), ece=float(ece), log_loss=float(T.log_loss(y, z).mean()))


def table(files, name):
    """One row per system for one hospital (files: list of (System, prediction table))."""
    code, w = draws(files[0][1].group.to_numpy())
    y = files[0][1].label.to_numpy()
    rows, boots, right = [], {}, {}
    for s, d in files:
        assert (d.file.to_numpy() == files[0][1].file.to_numpy()).all()
        point, boot, fp, fn = evaluate(y, d.flag, d.logit, code, w)
        r = dict(key=s.key, system=s.name, family=s.family, FP=fp, FN=fn, wrong=fp + fn, n=len(d), **point, **calibration(y, d.logit.to_numpy()))
        for k in STATS:
            r[k + "_low"], r[k + "_high"] = interval(boot[k])
        cut = s.settings()["slice_cut"]
        ones = [evaluate(y, d[f"logit_fold{f}"] >= cut, d[f"logit_fold{f}"], code, w[:1])[0] for f in range(5)]
        for k in ("accuracy", "F1", "AUC"):
            r["one_network_" + k] = float(np.mean([o[k] for o in ones]))
        p = T.patient_table(d)
        flag = p.score >= s.settings()["patient_cut"]
        r.update(patients=len(p), patient_FP=int((flag & (p.label == 0)).sum()), patient_FN=int((~flag & (p.label == 1)).sum()))
        rows.append(r)
        boots[s.key], right[s.key] = boot, d.flag.to_numpy() == y
    r = pd.DataFrame(rows).set_index("key", drop=False)
    if MAIN in boots:
        for k in r.index:
            for m in ("accuracy", "F1", "AUC"):
                r.loc[k, f"main_minus_this_{m}"] = r.loc[MAIN, m] - r.loc[k, m]
                r.loc[k, f"main_minus_this_{m}_low"], r.loc[k, f"main_minus_this_{m}_high"] = interval(boots[MAIN][m] - boots[k][m])
            if k != MAIN:
                r.loc[k, "p"] = swap_test(right[MAIN], right[k], code)
        std = r.index[r.family == "standard"]
        if len(std):
            r.loc[std, "p_holm"] = holm(r.loc[std, "p"])
    r.to_csv(OUT / f"{name}.csv", index=False)
    return r


def external():
    f = S.OUT / "external"
    files = [(s, pd.read_csv(f / f"{s.key}.csv")) for s in S.ALL if (f / f"{s.key}.csv").exists()]
    r = table(files, "rania")
    nano = [(s, pd.read_csv(f / f"{s.key}_nano_boxes.csv")) for s in S.TWIN + S.STANDARD if (f / f"{s.key}_nano_boxes.csv").exists()]
    if nano:
        table(nano, "rania_nano_boxes")
    return r


def exact_p(d):
    """The P value of swap_test with all exchanges counted instead of 10,000 random ones. d: difference of right answers per group."""
    ways = {0: 1}
    for x in (int(v) for v in d if v):
        new = {}
        for k, n in ways.items():
            new[k + x], new[k - x] = new.get(k + x, 0) + n, new.get(k - x, 0) + n
        ways = new
    return sum(n for k, n in ways.items() if abs(k) >= abs(int(sum(d)))) / sum(ways.values())


def person_groups():
    """The Rania comparison with groups of persons instead of the first linked groups (plan, point 14)."""
    f, files, person = S.OUT / "external", [], person_of()
    for s in S.ALL:
        if (f / f"{s.key}.csv").exists():
            d = pd.read_csv(f / f"{s.key}.csv")
            files.append((s, d.assign(first_group=d.group, group=d.patient_key.map(person))))
    r = table(files, "rania_person_groups")
    main = next(d for s, d in files if s.key == MAIN)
    for s, d in files:
        if s.key != MAIN:
            v = (main.flag == main.label).astype(int) - (d.flag == d.label).astype(int)
            r.loc[s.key, "p_exact"], r.loc[s.key, "p_exact_first_groups"] = exact_p(v.groupby(main.group).sum()), exact_p(v.groupby(main.first_group).sum())
    std = r.index[r.family == "standard"]
    for c in ("p_exact", "p_exact_first_groups"):
        r.loc[std, c + "_holm"] = holm(r.loc[std, c])
    r.to_csv(OUT / "rania_person_groups.csv", index=False)
    return r


def same_person():
    """Rania persons whose stone-free slices and slices with a stone are both in the collection (plan, point 17)."""
    f, person, rows = S.OUT / "external", person_of(), []
    for s in S.ALL:
        if (f / f"{s.key}.csv").exists():
            d = pd.read_csv(f / f"{s.key}.csv")
            g = d.patient_key.map(person)
            both = d.groupby(g).label.transform("nunique") == 2
            q, h, wrong = d[both], g[both], (d.flag != d.label)
            order = [(a.logit[a.label == 1].to_numpy()[:, None] > a.logit[a.label == 0].to_numpy()).mean() for _, a in q.groupby(h)]
            rows.append(dict(key=s.key, system=s.name, persons=h.nunique(), numbers=q.patient_key.nunique(), slices=len(q), stone=int(q.label.sum()), FP=int((wrong & (d.label == 0))[both].sum()),
                             FN=int((wrong & (d.label == 1))[both].sum()), wrong=int(wrong[both].sum()), accuracy=1 - wrong[both].mean(), auc_within_person=float(np.mean(order)),
                             other_slices=int((~both).sum()), other_wrong=int(wrong[~both].sum())))
    r = pd.DataFrame(rows).set_index("key", drop=False)
    r.to_csv(OUT / "rania_same_person.csv", index=False)
    return r


def unaffected():
    """Held-out development slices whose person was in no training part of their network (plan, point 14), and Rania with settings from them only."""
    d, fold = T.dev_table()
    g, rows, small = d.patient_key.map(person_of()).to_numpy(), [], []
    clean = np.ones(len(d), bool)
    for k in range(5):
        clean[fold == k] = ~np.isin(g[fold == k], g[fold != k])
    keep = set(d.file[clean])
    for s in S.ALL:
        if not s.ready():
            continue
        h, st = s.held_out(), s.settings()
        wrong = ((st["a"] * h.score + st["b"] >= st["slice_cut"]) != (h.label == 1))
        c = h.file.isin(keep)
        q, m = T.settings_from(h[c].reset_index(drop=True)), pd.read_csv(S.OUT / "external" / f"{s.key}.csv")
        flag = q["a"] * (m.logit - st["b"]) / st["a"] + q["b"] >= q["slice_cut"]
        rows.append(dict(key=s.key, system=s.name, clean_n=int(c.sum()), affected_n=int((~c).sum()), wrong=int(wrong.sum()), clean_wrong=int(wrong[c].sum()), clean_FP=int((wrong & (h.label == 0))[c].sum()),
                         clean_FN=int((wrong & (h.label == 1))[c].sum()), accuracy=1 - wrong.mean(), clean_accuracy=1 - wrong[c].mean(), rania_wrong=int((m.flag != m.label).sum()),
                         rania_wrong_clean_settings=int((flag != (m.label == 1)).sum()), rania_FP_clean_settings=int((flag & (m.label == 0)).sum()), rania_FN_clean_settings=int((~flag & (m.label == 1)).sum())))
        f = S.OUT / "detection_limit" / f"{s.key}.csv"
        if f.exists():
            z = pd.read_csv(f)
            z = z[z.inserted]
            for (gen, part, size), v in z.groupby(["generator", "part", "size"]):
                w = v[v.file.isin(keep)]
                small.append(dict(key=s.key, generator=gen, part=part, size=size, n=len(v), flag=v.flag.mean(), clean_n=len(w), clean_flag=w.flag.mean()))
    pd.DataFrame(small).to_csv(OUT / "detection_limit_unaffected.csv", index=False)
    r = pd.DataFrame(rows).set_index("key", drop=False)
    r.to_csv(OUT / "development_unaffected.csv", index=False)
    return r


def development():
    """Held-out folds of the two development hospitals. Temperature and cut-off were fitted on the same scores."""
    files = []
    for s in S.ALL:
        if s.ready():
            h, st = s.held_out().sort_values("file"), s.settings()
            h["logit"] = st["a"] * h.score + st["b"]
            h["flag"] = (h.logit >= st["slice_cut"]).astype(int)
            for k in range(5):
                h[f"logit_fold{k}"] = h.logit                 # each slice has one held-out score only
            files.append((s, h.reset_index(drop=True)))
    return table(files, "development")


def single_networks():
    """Errors on Rania of every single fold network, with the settings of its system (plan, point 19). Saved scores only."""
    rows = []
    for s in S.ALL:
        f = S.OUT / "external" / f"{s.key}.csv"
        if f.exists():
            d, cut = pd.read_csv(f), s.settings()["slice_cut"]
            rows += [dict(key=s.key, system=s.name, family=s.family, fold=k, wrong=int(((d[f"logit_fold{k}"] >= cut) != (d.label == 1)).sum()), n=len(d)) for k in range(5)]
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "rania_single_networks.csv", index=False)
    return r.pivot(index="key", columns="fold", values="wrong").assign(mean=lambda q: q.mean(axis=1))


def all_hospitals_unaffected():
    """The five folds over all hospitals: slices with and without other slices of the same person in training (plan, point 20). Saved scores only."""
    h = pd.read_csv(T.RUNS / "cv201_predictions.csv")         # answers as in the paper: probability of at least 0.5, no cut-off fitted
    g, wrong = h.patient_key.map(person_of()), h.flag != h.label
    m = pd.read_csv(T.RUNS / "results/metrics.csv").query("test == 'cv201' and level == 'slice'").iloc[0]
    assert wrong.sum() == m.FP + m.FN
    clean = g.groupby(g).transform("size") == h.groupby([g, "fold"]).file.transform("size")      # all slices of the person in one fold
    r = pd.DataFrame([dict(part=n, slices=int(m.sum()), wrong=int(wrong[m].sum()), FP=int((wrong & (h.label == 0))[m].sum()), FN=int((wrong & (h.label == 1))[m].sum()), accuracy=1 - wrong[m].mean())
                      for n, m in (("all", clean | True), ("unaffected", clean), ("affected", ~clean))])
    r.to_csv(OUT / "all_hospitals_unaffected.csv", index=False)
    return r


def detection_limit():
    rows = []
    for s in S.ALL:
        f = S.OUT / "detection_limit" / f"{s.key}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        for (gen, part, size), q in d[d.inserted].groupby(["generator", "part", "size"]):
            code, w = draws(q.group.to_numpy())
            n = np.bincount(code, minlength=w.shape[1])
            r = dict(key=s.key, system=s.name, generator=gen, part=part, size=size, n=len(q))
            for c in ("flag", "pointed_at_stone", "right_kidney"):
                if c in q and q[c].notna().all():
                    v = (w @ np.bincount(code, q[c], minlength=w.shape[1])) / (w @ n)
                    r[c] = q[c].mean()
                    r[c + "_low"], r[c + "_high"] = interval(v)
            rows.append(r)
    r = pd.DataFrame(rows)
    if len(r):
        r.to_csv(OUT / "detection_limit.csv", index=False)
    return r


def exact(k, n):
    from scipy.stats import beta
    return (0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)), (1.0 if k == n else beta.ppf(0.975, k + 1, n - k))


def bangladesh():
    rows = []
    for s in S.ALL:
        f = S.OUT / "bangladesh" / f"{s.key}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        r = dict(key=s.key, system=s.name)
        for lab, c in ((1, "sensitivity"), (0, "false_alarms")):
            q = d[d.label == lab]
            k = int(q.flag.sum())
            r.update({c: k / len(q), c + "_n": len(q), c + "_k": k})
            r[c + "_low"], r[c + "_high"] = exact(k, len(q))  # images treated as independent: too narrow, said in the paper
            q = q[q.both_sides]
            r[c + "_both_kidneys"], r[c + "_both_kidneys_n"] = q.flag.mean(), len(q)
        rows.append(r)
    r = pd.DataFrame(rows)
    if len(r):
        r.to_csv(OUT / "bangladesh.csv", index=False)
    return r


def deferral():
    """Primary model: how many slices are sent to a radiologist, and how right are the others?"""
    d = pd.read_csv(T.RUNS / "Rania_predictions.csv")
    cut = json.loads((T.RUNS / "locked.json").read_text())["settings"]["slice_cut"]
    far = np.abs(d.logit - cut)
    rows = [dict(answered=float(m.mean()), wrong=int((d.flag != d.label)[m].sum()), n=int(m.sum()))
            for m in (far >= q for q in np.r_[0, np.quantile(far, np.linspace(0, 0.95, 96))])]
    pd.DataFrame(rows).drop_duplicates().to_csv(OUT / "rania_deferral.csv", index=False)
    u = d.unsure == 1
    q = d[~u]
    json.dump(dict(unsure=int(u.sum()), unsure_share=float(u.mean()), wrong_in_unsure=int((d.flag != d.label)[u].sum()), sure=len(q),
                   sure_FP=int(((q.flag == 1) & (q.label == 0)).sum()), sure_FN=int(((q.flag == 0) & (q.label == 1)).sum())),
              open(OUT / "rania_unsure.json", "w"), indent=1)


def subgroups():
    """Primary model on Rania by sex, and by number of kidneys found by the detector."""
    d = pd.read_csv(T.RUNS / "Rania_predictions.csv")
    t = S.D.load_table().set_index("file").loc[d.file]
    parts = {"men": d.file.str.contains("_M_").to_numpy(), "women": d.file.str.contains("_F_").to_numpy(), "both kidneys found": t.both_sides.to_numpy().astype(bool)}
    parts["a kidney not found"] = ~parts["both kidneys found"]
    rows = []
    for name, m in parts.items():
        q = d[m]
        code, w = draws(q.group.to_numpy())
        point, boot, fp, fn = evaluate(q.label.to_numpy(), q.flag, q.logit, code, w)
        rows.append(dict(part=name, slices=len(q), patients=q.patient_key.nunique(), FP=fp, FN=fn, **point, **{f"{k}_{e}": v for k in STATS for e, v in zip(("low", "high"), interval(boot[k]))}))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "rania_parts.csv", index=False)
    print("\n", r[["part", "slices", "patients", "FP", "FN", "accuracy", "accuracy_low", "accuracy_high", "sensitivity", "specificity"]].round(4).to_string())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    show = ["FP", "FN", "accuracy", "accuracy_low", "accuracy_high", "F1", "AUC", "one_network_accuracy", "main_minus_this_accuracy", "main_minus_this_accuracy_low", "main_minus_this_accuracy_high", "p", "p_holm"]
    for name, f in (("Rania", external), ("Rania, person groups", person_groups), ("FA and ME, held out", development)):
        r = f()
        print("\n", name, "\n", r[[c for c in show if c in r]].round(4).to_string())
    print("\n Rania, same person with and without a stone\n", same_person().round(4).to_string())
    print("\n Development slices whose person was never in training\n", unaffected().round(4).to_string())
    print("\n Rania, errors of the single networks\n", single_networks().to_string())
    print("\n Five folds over all hospitals\n", all_hospitals_unaffected().round(4).to_string())
    deferral()
    subgroups()
    for f in (detection_limit, bangladesh):
        r = f()
        if len(r):
            print("\n", r.round(3).to_string())


if __name__ == "__main__":
    main()
