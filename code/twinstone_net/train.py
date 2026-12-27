"""TwinStone-Net, part 3: training, choosing the size, and testing.

  python train.py dry                       check everything, learning switched off (weights cannot change)
  python train.py main                      sizes s, m, l on FA/ME, 5 patient-grouped folds each
  python train.py choose                    pick the size from FA/ME only and lock all settings
  python train.py test                      score Rania with the locked model
  python train.py ablation                  chosen size with one idea removed at a time (FA/ME folds)
  python train.py hospitals                 hold out FA, then ME (chosen size)
  python train.py cv201                     5 patient-grouped folds over all three hospitals
  python train.py random_slices             5 folds over single slices (leaky; only to match papers that split this way)

Every run can be stopped and started again: finished folds are skipped.
Epochs are fixed in advance and the last (averaged) weights are used, so the held-out fold never
steers training and its scores are honest.
"""
import argparse
import gc
import hashlib
import json
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import default_collate

import data as D
import model as M

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
DEV = torch.device("cuda")
CFG = dict(epochs=24, per_epoch=1536, batch=12, lr=1e-4, head_lr=5e-4, wd=0.05, warmup=1, ema=0.998, folds=5, seed=42)
VARIANTS = {                         # each removes exactly one idea
    "full": {},
    "no_twins": dict(pairs=False),
    "no_enlarging": dict(enlarge=1.0),        # kidney at its original size
    "no_stone_channels": dict(stone_channels=False),
    "no_kidney_limit": dict(kidney_only=False),
    "mean_pooling": dict(pooling="mean"),
}


def amp():
    return torch.autocast("cuda", torch.bfloat16)


def make_net(size, variant):
    o = VARIANTS[variant]
    return M.TwinStoneNet(size, stone_channels=o.get("stone_channels", True), kidney_only=o.get("kidney_only", True),
                          pooling=o.get("pooling", "sizes")).to(DEV, memory_format=torch.channels_last)


class Batches:
    """Prepares batches in threads of this one process. (Worker processes used up the page file
    on Windows and the run froze.) Every item has its own random seed, so the order in which the
    threads finish changes nothing."""

    def __init__(self, ds, batch, sampler=None, drop_last=False, threads=8):
        self.ds, self.batch, self.sampler, self.drop_last, self.threads = ds, batch, sampler, drop_last, threads

    def __len__(self):
        n = len(self.sampler if self.sampler is not None else self.ds)
        return n // self.batch if self.drop_last else math.ceil(n / self.batch)

    def make(self, ids):
        return {k: v.pin_memory() for k, v in default_collate([self.ds[i] for i in ids]).items()}

    def __iter__(self):
        ids = list(self.sampler) if self.sampler is not None else list(range(len(self.ds)))
        jobs = (ids[j * self.batch:(j + 1) * self.batch] for j in range(len(self)))
        with ThreadPoolExecutor(self.threads) as pool:
            waiting = deque(pool.submit(self.make, j) for j in islice(jobs, 2 * self.threads))
            while waiting:
                b = waiting.popleft().result()
                waiting.extend(pool.submit(self.make, j) for j in islice(jobs, 1))
                yield b


@torch.inference_mode()
def score(net, dl):
    net.eval()
    out, sides = [], []
    for b in dl:
        x, s = b["x"].to(DEV, non_blocking=True).flatten(0, 1), b["support"].to(DEV, non_blocking=True).flatten(0, 1)
        with amp():
            k, _ = net(x, s[:, 0], s[:, 1])
        k = k.float().view(-1, 2)
        sides.append(k.cpu().numpy())
        out.append(M.slice_score(k).cpu().numpy())
    return np.concatenate(out).astype(float), np.concatenate(sides).astype(float)


def fit(table, tr, va, size, variant, folder, cfg, dry=0):
    """Train on rows `tr`, then score rows `va` once with the final averaged weights."""
    if (folder / "done.json").exists():
        return pd.read_csv(folder / "held_out.csv")
    folder.mkdir(parents=True, exist_ok=True)
    o = VARIANTS[variant]
    gc.collect()
    torch.cuda.empty_cache()                                  # a full card spills into slow shared memory
    torch.manual_seed(cfg["seed"])
    net = make_net(size, variant)
    start = [p.detach().clone() for p in net.parameters()] if dry else None
    body = [p for n, p in net.named_parameters() if n.split(".")[0] in ("stem", "stage1", "down1", "stage2", "down2", "stage3")]
    ids = {id(p) for p in body}
    head = [p for p in net.parameters() if id(p) not in ids]
    no_wd = lambda ps: [p for p in ps if p.ndim < 2]
    wd = lambda ps: [p for p in ps if p.ndim >= 2]
    groups = [dict(params=f(ps), lr=lr, base=lr, weight_decay=w) for ps, lr in ((body, cfg["lr"]), (head, cfg["head_lr"]))
              for f, w in ((wd, cfg["wd"]), (no_wd, 0.0))]
    opt = torch.optim.AdamW(groups)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg["ema"]))

    enlarge = o.get("enlarge", D.OUT / D.VIEW)
    t_tr = table.iloc[tr]
    ds = D.Slices(t_tr, True, o.get("pairs", True), enlarge, cfg["seed"])
    dl = Batches(ds, cfg["batch"], sampler=D.Balanced(t_tr, cfg["per_epoch"], cfg["seed"]), drop_last=True)
    steps = len(dl) * cfg["epochs"]
    step, log = 0, []
    torch.cuda.reset_peak_memory_stats()
    for ep in range(cfg["epochs"]):
        net.train()
        t0, parts = time.time(), []
        for b in dl:
            warm = cfg["warmup"] * len(dl)
            f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
            for g in opt.param_groups:
                g["lr"] = 0.0 if dry else g["base"] * f       # a dry run never learns
            b = {k: v.to(DEV, non_blocking=True) for k, v in b.items()}
            opt.zero_grad(set_to_none=True)
            for half in (0, 1):                                # two halves: size l would not fit on 12 GB otherwise
                loss, p, _ = M.twin_loss(net, {k: v[half::2] for k, v in b.items()}, autocast=amp())
                assert torch.isfinite(loss), p
                (loss / 2).backward()
                parts.append(p)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            ema.update_parameters(net)
            step += 1
            if dry and step == 30:
                t0 = time.time()                              # do not count the start-up in the speed
            if dry and step >= dry:
                break
        log.append(dict(epoch=ep + 1, seconds=round(time.time() - t0, 1), **pd.DataFrame(parts).mean().round(4).to_dict()))
        print(folder.name, log[-1], flush=True)
        if dry:
            break
    peak = torch.cuda.max_memory_allocated() / 2**30
    if dry:
        same = all(torch.equal(a, p.detach()) for a, p in zip(start, net.parameters()))
        same &= all(torch.equal(a, p.detach()) for a, p in zip(start, ema.module.parameters()))
        per = (time.time() - t0) / (dry - 30)
        return dict(weights_unchanged=same, peak_gb=round(peak, 2), seconds_per_step=round(per, 3),
                    minutes_per_fold=round(per * steps / 60, 1), last_loss=parts[-1])

    held = table.iloc[va].copy()
    if len(va):
        z, k = score(ema.module, Batches(D.Slices(held, False, enlarge=enlarge), 16))
        held["score"], held["kidney0"], held["kidney1"] = z, k[:, 0], k[:, 1]
        no = held[held.label == 0]
        for d in (2, 3, 4, 5, 8, 32):                         # how small a stone does this fold's model see?
            held.loc[no.index, f"inserted_{d}px"] = score(ema.module, Batches(TwinOnly(no, d, enlarge, cfg["seed"]), 16))[0]
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in ema.module.state_dict().items()}, folder / "model.pt")
    pd.DataFrame(log).to_csv(folder / "log.csv", index=False)
    held.to_csv(folder / "held_out.csv", index=False)
    json.dump(dict(size=size, variant=variant, params=M.count(net), peak_gb=peak, cfg=cfg), open(folder / "done.json", "w"), indent=1)
    return held


class TwinOnly(torch.utils.data.Dataset):
    """Stone-free slices with one inserted stone of a fixed size (for the blind-spot curve)."""

    def __init__(self, table, diameter, enlarge, seed):
        self.d = D.Slices(table, False, enlarge=enlarge, seed=seed, diameter=diameter)

    def __len__(self):
        return len(self.d)

    def __getitem__(self, i):
        q = self.d[i]
        if q["has_twin"]:
            q["x"][q["side"]] = q["twin"]
        return q


def run_folds(name, table, fold, size, variant, cfg):
    out = []
    for f in range(cfg["folds"]):
        tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        if name != "random_slices":
            assert not set(table.group.iloc[tr]) & set(table.group.iloc[va])
        h = fit(table, tr, va, size, variant, RUNS / name / f"{size}_{variant}_fold{f}", cfg)
        out.append(h.assign(fold=f))
    return pd.concat(out)


# ---------------------------------------------------------------- settings chosen on held-out folds
def temperature(y, z):
    from scipy.optimize import minimize
    f = lambda q: np.mean(np.logaddexp(0, -(2 * y - 1) * (z * np.exp(q[0]) + q[1])))
    r = minimize(f, [0.0, 0.0], method="Nelder-Mead")
    return float(np.exp(r.x[0])), float(r.x[1])


def best_cut(y, z):
    """Cut-off with the highest balanced accuracy; the middle of the best range if tied."""
    s = np.unique(z)
    c = np.r_[s[0] - 1, (s[1:] + s[:-1]) / 2, s[-1] + 1]
    b = np.array([((z[y == 1] >= q).mean() + (z[y == 0] < q).mean()) / 2 for q in c])
    ok = np.flatnonzero(b >= b.max() - 1e-12)
    return float(c[ok[len(ok) // 2]])


def patient_table(d, col="logit"):
    top2 = lambda v: np.sort(v)[-2:].mean()
    return d.groupby("patient_key").agg(label=("label", "max"), score=(col, top2), slices=("label", "size"))


def settings_from(h):
    """Temperature, cut-offs and the 'ask a radiologist' band, all from held-out fold scores."""
    y = h.label.to_numpy()
    a, b = temperature(y, h.score.to_numpy())
    h = h.assign(logit=a * h.score + b)
    cut = best_cut(y, h.logit.to_numpy())
    p = patient_table(h)
    far = np.sort(np.abs(h.logit - cut)[(h.logit >= cut).astype(int) != h.label].to_numpy())[::-1]
    allowed = int(0.002 * len(h))                             # at most 0.2% of slices confidently wrong
    band = float(far[allowed]) if len(far) > allowed else 0.0
    return dict(a=a, b=b, slice_cut=cut, patient_cut=best_cut(p.label.to_numpy(), p.score.to_numpy()), unsure_band=band)


def log_loss(y, z):
    return np.logaddexp(0, -(2 * y - 1) * z)


def dev_table():
    t = D.load_table()
    d = t[t.hospital != "RA"]
    return d, D.grouped_folds(d, CFG["folds"], CFG["seed"])


def choose():
    """FA/ME only: the smallest size whose held-out loss is within one standard error of the best."""
    rows, held = [], {}
    d, fold = dev_table()
    for s in "sml":
        h = run_folds("main", d, fold, s, "full", CFG)
        st = settings_from(h)
        z = st["a"] * h.score + st["b"]
        g = pd.Series(log_loss(h.label.to_numpy(), z.to_numpy())).groupby(h.group.to_numpy()).mean()
        r = dict(size=s, loss=g.mean(), se=g.std(ddof=1) / math.sqrt(len(g)), wrong=int(((z >= st["slice_cut"]).astype(int) != h.label).sum()), of=len(h))
        no = h[h.label == 0]
        r.update({c: float((st["a"] * no[c] + st["b"] >= st["slice_cut"]).mean()) for c in no if c.startswith("inserted_")})
        rows.append(r)
        held[s] = st
    r = pd.DataFrame(rows)
    best = r.loc[r.loss.idxmin()]
    pick = r[r.loss <= best.loss + best.se].iloc[0]["size"]   # rows go from small to large
    r.to_csv(RUNS / "size_choice_FA_ME.csv", index=False)
    print(r.round(4).to_string())
    lock = dict(size=pick, settings=held[pick], cfg=CFG,
                code={f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ("data.py", "model.py", "train.py")},
                weights={f"fold{f}": hashlib.sha256((RUNS / f"main/{pick}_full_fold{f}/model.pt").read_bytes()).hexdigest() for f in range(CFG["folds"])})
    if (RUNS / "locked.json").exists():
        print("already locked:", json.loads((RUNS / "locked.json").read_text())["size"])
        return
    json.dump(lock, open(RUNS / "locked.json", "w"), indent=1)
    print("locked size:", pick)


def locked():
    f = RUNS / "locked.json"
    if not f.exists():
        raise SystemExit("Run 'python train.py choose' first. The test hospital stays closed until the settings are locked.")
    return json.loads(f.read_text())


def average_of_folds(name, table, size, settings, cfg, variant="full"):
    """Mean score of the five fold models on a hospital that none of them saw."""
    zs, ks = [], []
    dl = Batches(D.Slices(table, False, enlarge=VARIANTS[variant].get("enlarge", D.OUT / D.VIEW)), 16)
    for f in range(cfg["folds"]):
        net = make_net(size, variant)
        net.load_state_dict(torch.load(RUNS / name / f"{size}_{variant}_fold{f}/model.pt", map_location="cpu", weights_only=True))
        z, k = score(net, dl)
        zs.append(z)
        ks.append(k)
    a, b = settings["a"], settings["b"]
    out = table[["file", "path", "hospital", "patient_key", "group", "label"]].copy()
    for f, z in enumerate(zs):
        out[f"logit_fold{f}"] = a * z + b
    out["logit"] = a * np.mean(zs, 0) + b
    out["kidney0"], out["kidney1"] = (a * np.mean(ks, 0) + b).T
    out["flag"] = (out.logit >= settings["slice_cut"]).astype(int)
    out["unsure"] = (np.abs(out.logit - settings["slice_cut"]) <= settings["unsure_band"]).astype(int)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["dry", "main", "choose", "test", "ablation", "hospitals", "cv201", "random_slices"])
    ap.add_argument("--sizes", default="sml")
    a = ap.parse_args()
    RUNS.mkdir(exist_ok=True)
    torch.backends.cudnn.benchmark = False                   # batch shapes vary, so searching each time is slower
    if a.what == "dry":
        d, fold = dev_table()
        rep = {}
        for s in a.sizes:
            rep[s] = fit(d, np.flatnonzero(fold != 0), np.flatnonzero(fold == 0), s, "full", RUNS / "dry" / s, CFG, dry=110)
            print(s, rep[s], flush=True)
        json.dump(rep, open(RUNS / "dry_run.json", "w"), indent=1)
    elif a.what == "main":
        d, fold = dev_table()
        for s in a.sizes:
            run_folds("main", d, fold, s, "full", CFG)
    elif a.what == "choose":
        choose()
    elif a.what == "test":
        k = locked()
        for f, h in k["weights"].items():
            now = hashlib.sha256((RUNS / f"main/{k['size']}_full_{f}/model.pt").read_bytes()).hexdigest()
            assert now == h, "The locked weights have changed."
        t = D.load_table()
        out = average_of_folds("main", t[t.hospital == "RA"], k["size"], k["settings"], k["cfg"])
        out.to_csv(RUNS / "Rania_predictions.csv", index=False)
        with open(RUNS / "Rania_access_log.csv", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{hashlib.sha256((RUNS / 'locked.json').read_bytes()).hexdigest()}\n")
        print("now run: python evaluate.py")
    elif a.what == "ablation":
        k = locked()
        d, fold = dev_table()
        for v in list(VARIANTS)[1:]:
            run_folds("main", d, fold, k["size"], v, k["cfg"])
    elif a.what == "hospitals":
        k = locked()
        t = D.load_table()
        for h in ("FA", "ME"):
            d = t[t.hospital != h]
            held = run_folds(f"without_{h}", d, D.grouped_folds(d, k["cfg"]["folds"], k["cfg"]["seed"]), k["size"], "full", k["cfg"])
            average_of_folds(f"without_{h}", t[t.hospital == h], k["size"], settings_from(held), k["cfg"]).to_csv(RUNS / f"{h}_predictions.csv", index=False)
    else:
        k = locked()
        t = D.load_table()
        if a.what == "cv201":
            fold = D.grouped_folds(t, 5, k["cfg"]["seed"])
        else:
            from sklearn.model_selection import StratifiedKFold
            fold = np.empty(len(t), int)
            for f, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=k["cfg"]["seed"]).split(t, t.hospital + t.label.astype(str))):
                fold[v] = f
        h = run_folds(a.what, t, fold, k["size"], "full", k["cfg"])
        h["logit"] = h.score                                  # plain 0.5 probability cut-off, nothing tuned
        h["flag"], h["unsure"] = (h.logit >= 0).astype(int), 0
        h.to_csv(RUNS / f"{a.what}_predictions.csv", index=False)


if __name__ == "__main__":
    main()
