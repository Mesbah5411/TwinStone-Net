"""TwinStone-Net, part 4: result tables. Reads the prediction files in runs/ and writes runs/results/.

python evaluate.py        (uses whatever is finished: Rania, FA, ME, cv201, random_slices, ablations)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import train as T

HERE = Path(__file__).resolve().parent
# Predictions of two earlier models of the authors. They are not part of the paper and may be missing.
OLD6 = HERE.parent / "yolo_stone_test_20261223/Rania_slice_predictions.csv"
OLD11 = HERE.parent / "results_code11_trustworthy/main/external/slice_predictions.csv"
STATS = ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "F1", "AUC"]


def metrics(y, f, z):
    y, f, z = np.asarray(y, int), np.asarray(f, int), np.asarray(z, float)
    tp, fp, fn, tn = (y & f).sum(), ((1 - y) & f).sum(), (y & (1 - f)).sum(), ((1 - y) & (1 - f)).sum()
    se, sp = tp / max(1, tp + fn), tn / max(1, tn + fp)
    return dict(n=len(y), FP=int(fp), FN=int(fn), accuracy=(tp + tn) / len(y), balanced_accuracy=(se + sp) / 2, sensitivity=se,
                specificity=sp, precision=tp / max(1, tp + fp), F1=2 * tp / max(1, 2 * tp + fp + fn),
                AUC=roc_auc_score(y, z) if 0 < y.sum() < len(y) else np.nan)


def bootstrap(d, systems, reps=2000):
    """Patients (linked groups) are drawn, not slices. Returns intervals, and differences to the first system."""
    rng, idx = np.random.default_rng(0), list(d.groupby("group").indices.values())
    draws = {s: [] for s in systems}
    y = d.label.to_numpy()
    for _ in range(reps):
        ix = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        for s, (f, z) in systems.items():
            m = metrics(y[ix], f[ix], z[ix])
            draws[s].append([m[k] for k in STATS])
    first = np.array(draws[next(iter(systems))])
    rows = []
    for s, v in draws.items():
        v = np.array(v)
        for j, k in enumerate(STATS):
            lo, hi = np.nanpercentile(v[:, j], [2.5, 97.5])
            a, b = np.nanpercentile(first[:, j] - v[:, j], [2.5, 97.5])
            rows.append(dict(system=s, metric=k, low=lo, high=hi, new_minus_this_low=a, new_minus_this_high=b))
    return pd.DataFrame(rows)


def other_settings(runs, name):
    return T.settings_from(pd.concat([pd.read_csv(p) for p in sorted((runs / f"without_{name}").glob("*/held_out.csv"))]))


def main():
    runs, out = T.RUNS, T.RUNS / "results"
    out.mkdir(exist_ok=True)
    k = T.locked()
    rows = []
    for name in ("Rania", "FA", "ME", "cv201", "random_slices"):
        f = runs / f"{name}_predictions.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        rows.append(dict(test=name, level="slice", system="TwinStone-Net", **metrics(d.label, d.flag, d.logit)))
        one = [c for c in d if c.startswith("logit_fold")]
        if one:                                               # the small single network, without averaging five of them
            cut1 = k["settings"]["slice_cut"] if name == "Rania" else other_settings(runs, name)["slice_cut"]
            m = pd.DataFrame([metrics(d.label, d[c] >= cut1, d[c]) for c in one]).mean().to_dict()
            rows.append(dict(test=name, level="slice", system="TwinStone-Net, one network (mean of 5)", **m))
        sure = d[d.unsure == 0]
        rows.append(dict(test=name, level=f"slice, sure answers only ({len(sure) / len(d):.1%} of slices)", system="TwinStone-Net",
                         **metrics(sure.label, sure.flag, sure.logit)))
        cut = k["settings"]["patient_cut"]
        if name in ("FA", "ME"):
            cut = other_settings(runs, name)["patient_cut"]
        elif name != "Rania":
            cut = 0.0
        p = T.patient_table(d)
        rows.append(dict(test=name, level="patient", system="TwinStone-Net", **metrics(p.label, p.score >= cut, p.score)))
        if name == "Rania" and OLD6.exists() and OLD11.exists():
            o6 = pd.read_csv(OLD6)
            o6["file"] = o6.path.map(lambda q: Path(q).name)
            o11 = pd.read_csv(OLD11)
            o11["file"] = o11.path.map(lambda q: Path(q).name)
            o6, o11 = o6.set_index("file").loc[d.file], o11.set_index("file").loc[d.file]
            assert (o6.label.to_numpy() == d.label.to_numpy()).all()
            systems = {"TwinStone-Net": (d.flag.to_numpy(), d.logit.to_numpy()),
                       "Paper (6 networks)": (o6.full_paper_flag.to_numpy(), o6.full_paper_margin.to_numpy()),
                       "Code 11 (9 networks)": (o11.pred_dev_min_error.to_numpy(), o11.p.to_numpy())}
            for s, (fl, z) in list(systems.items())[1:]:
                rows.append(dict(test=name, level="slice", system=s, **metrics(d.label, fl, z)))
            bootstrap(d, systems).to_csv(out / "Rania_intervals.csv", index=False)
            wrong = d[d.flag != d.label].assign(paper_flag=o6.full_paper_flag.to_numpy()[d.flag != d.label])
            wrong.to_csv(out / "Rania_wrong_slices_for_radiologist.csv", index=False)
    r = pd.DataFrame(rows)
    r.to_csv(out / "metrics.csv", index=False)
    print(r.round(4).to_string())

    # Ablation and blind spot, on the FA/ME held-out folds
    ab, curve = [], {}
    for v in T.VARIANTS:
        files = sorted((runs / "main").glob(f"{k['size']}_{v}_fold*/held_out.csv"))
        if len(files) == k["cfg"]["folds"]:
            h = pd.concat([pd.read_csv(p) for p in files])
            st = T.settings_from(h)
            z = st["a"] * h.score + st["b"]
            no = h[h.label == 0]
            curve[v] = {int(c[9:-2]): float((st["a"] * no[c] + st["b"] >= st["slice_cut"]).mean()) for c in no if c.startswith("inserted_")}
            ab.append(dict(variant=v, log_loss=T.log_loss(h.label.to_numpy(), z.to_numpy()).mean(), **metrics(h.label, z >= st["slice_cut"], z),
                           **{f"finds_{s}px": q for s, q in curve[v].items()}))
    if ab:
        pd.DataFrame(ab).to_csv(out / "ablation_FA_ME.csv", index=False)
        print(pd.DataFrame(ab).round(4).to_string())
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        if (HERE / "blind_spot_check.csv").exists():
            old = pd.read_csv(HERE / "blind_spot_check.csv").query("stone_px > 0")
            ax.plot(old.stone_px, 100 * old.flagged_share, "o--", color="#8a8a8a", label="Paper model (6 networks)")
        for v, c in curve.items():
            if v in ("full", "no_twins"):
                ax.plot(list(c), [100 * q for q in c.values()], "o-", color={"full": "#1f5fbf", "no_twins": "#d9822b"}[v],
                        label={"full": "TwinStone-Net", "no_twins": "TwinStone-Net without twins"}[v])
        ax.set(xscale="log", xticks=[2, 3, 4, 5, 8, 12, 20, 32], xticklabels=[2, 3, 4, 5, 8, 12, 20, 32], ylim=(0, 102),
               xlabel="Diameter of the inserted stone (original pixels)", ylabel="Slices flagged (%)")
        ax.minorticks_off()
        ax.legend(frameon=False)
        fig.savefig(out / "smallest_visible_stone.png", dpi=300)


if __name__ == "__main__":
    sys.exit(main())
