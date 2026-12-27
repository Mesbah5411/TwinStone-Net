"""Standard networks trained under the protocol of TwinStone-Net (same folds, sampler, steps, optimiser).

  python baselines.py cache            whole slices at 448 x 448
  python baselines.py speed            a few steps of each network, nothing saved
  python baselines.py train            all networks, 5 folds each (finished folds are skipped)

input "slice":   the body region of the slice, resized to 448 x 448 (what earlier studies feed, at higher resolution)
input "kidneys": the two enlarged kidney windows of TwinStone-Net, one shared network, same slice score
"""
import gc
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "twinstone_net"))
import cv2                                                                  # noqa: E402
import numpy as np                                                          # noqa: E402
import pandas as pd                                                         # noqa: E402
import torch                                                                # noqa: E402
import torch.nn.functional as F                                             # noqa: E402
import torchvision.models as tv                                             # noqa: E402
from torch import nn                                                        # noqa: E402

import data as D                                                            # noqa: E402
import model as M                                                           # noqa: E402
import train as T                                                           # noqa: E402

RUNS = HERE / "runs"
SIDE = 448
BODY = HERE / "cache_slices_448.npy"
CFG = T.CFG
NETS = {"mobilenet_v2": tv.mobilenet_v2, "mobilenet_v3_large": tv.mobilenet_v3_large, "efficientnet_b0": tv.efficientnet_b0,
        "densenet121": tv.densenet121, "resnet50": tv.resnet50, "efficientnet_v2_s": tv.efficientnet_v2_s,
        "convnext_tiny": tv.convnext_tiny, "swin_t": tv.swin_t}
PLAN = [(n, "slice") for n in NETS] + [(n, "kidneys") for n in ("mobilenet_v3_large", "efficientnet_b0", "resnet50", "convnext_tiny")]


def whole(gray, window=None):
    """Body region, aspect ratio kept, on a black 448 x 448 square."""
    x0, y0, x1, y1 = window or D.body_window(gray)
    b = gray[y0:y1, x0:x1]
    f = SIDE / max(b.shape)
    b = cv2.resize(b, (max(1, round(b.shape[1] * f)), max(1, round(b.shape[0] * f))), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    out = np.zeros((SIDE, SIDE), np.uint8)
    t, l = (SIDE - b.shape[0]) // 2, (SIDE - b.shape[1]) // 2
    out[t:t + b.shape[0], l:l + b.shape[1]] = b
    return out


def cache():
    if BODY.exists():
        return
    t = D.load_table()
    a = np.stack([whole(D.read_gray(p)) for p in t.path])
    np.save(BODY, a)
    print("cached", a.shape)


def grey(z, v):
    """The grey-level part of data.view, for a picture that is already warped."""
    z = np.clip((z.astype(np.float32) - 100) * v["gain"] + 100 + v["bias"], 0, 255)
    z = 255 * (z / 255) ** v["gamma"]
    if v["blur"]:
        z = cv2.GaussianBlur(z, (0, 0), v["blur"] * 2)
    if v["noise"]:
        g = np.random.default_rng(v["seed"]).normal(0, v["noise"], (SIDE // 2, SIDE // 2)).astype(np.float32)
        z = z + cv2.resize(g, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)
    z = np.clip(np.rint(z), 0, 255).astype(np.uint8)
    if v["jpeg"]:
        z = cv2.imdecode(cv2.imencode(".jpg", z, [cv2.IMWRITE_JPEG_QUALITY, v["jpeg"]])[1], 0)
    return z


class Whole(torch.utils.data.Dataset):
    def __init__(self, table, train, seed=0, pictures=None):
        self.train, self.seed = train, seed
        self.row, self.y = table.index.to_numpy(), table.label.to_numpy(np.float32)
        self.px = np.load(BODY, mmap_mode="r") if pictures is None else pictures
        self.own = pictures is not None                       # pictures given in the order of the table

    def __len__(self):
        return len(self.y)

    def __getitem__(self, item):
        i, draw = item if isinstance(item, tuple) else (item, 0)
        x = np.array(self.px[i if self.own else self.row[i]])
        if self.train:
            rng = np.random.default_rng([self.seed, int(self.row[i]), draw])
            v = D.draw_view(rng)
            if rng.random() < 0.5:                            # the kidney windows get this from their mirroring
                x = x[:, ::-1]
            m = cv2.getRotationMatrix2D((SIDE / 2, SIDE / 2), v["angle"], v["scale"])
            m[:, 2] += v["shift"]
            x = grey(cv2.warpAffine(np.ascontiguousarray(x), m, (SIDE, SIDE), flags=cv2.INTER_CUBIC, borderValue=0), v)
        return dict(x=np.ascontiguousarray(x)[None], y=self.y[i])


class Net(nn.Module):
    def __init__(self, name, pretrained=True):
        super().__init__()
        self.net = NETS[name](weights="IMAGENET1K_V1" if pretrained else None)
        if hasattr(self.net, "fc"):
            self.net.fc, self.head = nn.Linear(self.net.fc.in_features, 1), "fc"
        elif hasattr(self.net, "head"):
            self.net.head, self.head = nn.Linear(self.net.head.in_features, 1), "head"
        elif isinstance(self.net.classifier, nn.Linear):
            self.net.classifier, self.head = nn.Linear(self.net.classifier.in_features, 1), "classifier"
        else:
            self.net.classifier[-1], self.head = nn.Linear(self.net.classifier[-1].in_features, 1), "classifier"
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        """uint8 [B, H, W] -> one score per picture"""
        z = (x.unsqueeze(1).float().expand(-1, 3, -1, -1) / 255 - self.mean) / self.std
        return self.net(z.to(memory_format=torch.channels_last)).squeeze(1)


def slice_scores(net, x):
    """x [B, pictures per slice, H, W] -> one score per slice"""
    k = net(x.flatten(0, 1)).float().view(x.shape[:2])
    return k[:, 0] if x.shape[1] == 1 else M.slice_score(k)


@torch.inference_mode()
def score(net, ds, batch=16):
    net.eval()
    out = []
    for b in T.Batches(ds, batch):
        with T.amp():
            out.append(slice_scores(net, b["x"].to(T.DEV)).cpu().numpy())
    return np.concatenate(out).astype(float)


def dataset(kind, table, train):
    return Whole(table, train, CFG["seed"]) if kind == "slice" else D.Slices(table, train, pairs=False, seed=CFG["seed"])


def fit(name, kind, table, tr, va, folder, limit=0):
    if (folder / "done.json").exists():
        return
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(CFG["seed"])
    net = Net(name).to(T.DEV, memory_format=torch.channels_last)
    head = list(getattr(net.net, net.head).parameters())
    ids = {id(p) for p in head}
    body = [p for p in net.parameters() if id(p) not in ids]
    groups = [dict(params=[p for p in ps if (p.ndim >= 2) == w], lr=lr, base=lr, weight_decay=CFG["wd"] if w else 0.0)
              for ps, lr in ((body, CFG["lr"]), (head, CFG["head_lr"])) for w in (True, False)]
    opt = torch.optim.AdamW(groups)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(CFG["ema"]), use_buffers=True)
    t_tr = table.iloc[tr]
    dl = T.Batches(dataset(kind, t_tr, True), CFG["batch"], sampler=D.Balanced(t_tr, CFG["per_epoch"], CFG["seed"]), drop_last=True)
    steps, step, log = len(dl) * CFG["epochs"], 0, []
    torch.cuda.reset_peak_memory_stats()
    for ep in range(CFG["epochs"]):
        net.train()
        t0, losses = time.time(), []
        for b in dl:
            warm = CFG["warmup"] * len(dl)
            f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
            for g in opt.param_groups:
                g["lr"] = g["base"] * f
            x, y = b["x"].to(T.DEV, non_blocking=True), b["y"].to(T.DEV, non_blocking=True)
            with T.amp():
                z = slice_scores(net, x)
            loss = F.binary_cross_entropy_with_logits(z, y * 0.95 + 0.025)
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            ema.update_parameters(net)
            losses.append(loss.detach())
            step += 1
            if limit and step == limit // 2:
                torch.cuda.synchronize()
                t0 = time.time()
            if limit and step == limit:
                torch.cuda.synchronize()
                return dict(seconds_per_step=(time.time() - t0) / (limit - limit // 2), peak_gb=torch.cuda.max_memory_allocated() / 2**30)
        log.append(dict(epoch=ep + 1, seconds=round(time.time() - t0, 1), loss=float(torch.stack(losses).mean())))
    folder.mkdir(parents=True, exist_ok=True)
    held = table.iloc[va].copy()
    held["score"] = score(ema.module, dataset(kind, held, False))
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in ema.module.state_dict().items()}, folder / "model.pt")
    pd.DataFrame(log).to_csv(folder / "log.csv", index=False)
    held.to_csv(folder / "held_out.csv", index=False)
    json.dump(dict(net=name, input=kind, params=M.count(net), peak_gb=torch.cuda.max_memory_allocated() / 2**30, cfg=CFG), open(folder / "done.json", "w"), indent=1)
    auc = __import__("sklearn.metrics", fromlist=["x"]).roc_auc_score(held.label, held.score)
    print(time.strftime("%H:%M"), folder.name, "loss", round(log[-1]["loss"], 4), "held-out AUC", round(auc, 4), "seconds", round(sum(q["seconds"] for q in log)), flush=True)


def load(name, kind, fold):
    net = Net(name, False).to(T.DEV, memory_format=torch.channels_last)
    net.load_state_dict(torch.load(RUNS / f"{name}_{kind}_fold{fold}/model.pt", map_location="cpu", weights_only=True))
    return net.eval()


if __name__ == "__main__":
    what = sys.argv[1]
    cache()
    d, fold = T.dev_table()
    if what == "speed":
        for n, k in PLAN:
            q = fit(n, k, d, np.flatnonzero(fold != 0), np.flatnonzero(fold == 0), RUNS / "speed", limit=40)
            print(n, k, {a: round(b, 3) for a, b in q.items()}, "minutes per fold", round(q["seconds_per_step"] * 3072 / 60, 1), flush=True)
    if what == "train":
        for n, k in PLAN:
            for f in range(CFG["folds"]):
                tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                assert not set(d.group.iloc[tr]) & set(d.group.iloc[va])
                fit(n, k, d, tr, va, RUNS / f"{n}_{k}_fold{f}")
        print("ALL BASELINES FINISHED", flush=True)
