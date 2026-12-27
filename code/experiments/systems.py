"""One common interface for every trained system: TwinStone-Net (sizes, ablations) and the standard networks.

A system is a pair of (folder name of its five fold networks, function that scores prepared slices).
Settings (temperature, cut-off) always come from the system's own held-out FA/ME folds, by train.settings_from.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "twinstone_net"))
import numpy as np                                                          # noqa: E402
import pandas as pd                                                         # noqa: E402
import torch                                                                # noqa: E402

import baselines as B                                                       # noqa: E402
import data as D                                                            # noqa: E402
import model as M                                                           # noqa: E402
import train as T                                                           # noqa: E402

OUT = HERE.parent.parent / "results"
NICE = {"mobilenet_v2": "MobileNetV2", "mobilenet_v3_large": "MobileNetV3-Large", "efficientnet_b0": "EfficientNet-B0",
        "densenet121": "DenseNet-121", "resnet50": "ResNet-50", "efficientnet_v2_s": "EfficientNetV2-S",
        "convnext_tiny": "ConvNeXt-Tiny", "swin_t": "Swin-Tiny"}


class System:
    def __init__(self, key, name, family, **o):
        self.key, self.name, self.family, self.o = key, name, family, o

    def folder(self, f):
        if self.family == "twinstone":
            return T.RUNS / f"main/{self.o['size']}_{self.o['variant']}_fold{f}"
        return B.RUNS / f"{self.o['net']}_{self.o['kind']}_fold{f}"

    def ready(self):
        return all((self.folder(f) / "done.json").exists() for f in range(5))

    @property
    def windows(self):                                        # looks at the two kidney windows, not at the whole slice
        return self.family == "twinstone" or self.o["kind"] == "kidneys"

    @property
    def enlarge(self):
        return T.VARIANTS[self.o["variant"]].get("enlarge", D.OUT / D.VIEW) if self.family == "twinstone" else D.OUT / D.VIEW

    def load(self, f):
        if self.family != "twinstone":
            return B.load(self.o["net"], self.o["kind"], f)
        net = T.make_net(self.o["size"], self.o["variant"])
        net.load_state_dict(torch.load(self.folder(f) / "model.pt", map_location="cpu", weights_only=True))
        return net.eval()

    def held_out(self):
        return pd.concat([pd.read_csv(self.folder(f) / "held_out.csv").assign(fold=f) for f in range(5)])

    def settings(self):
        return T.settings_from(self.held_out())

    @torch.inference_mode()
    def score(self, net, x, support=None):
        """x uint8 [n, pictures, 448, 448] on the CPU, support [n, 2, 2, 448, 448] for TwinStone-Net."""
        x = torch.as_tensor(x).to(T.DEV)
        with T.amp():
            if self.family == "twinstone":
                s = torch.as_tensor(support).to(T.DEV).flatten(0, 1)
                k, e = net(x.flatten(0, 1), s[:, 0], s[:, 1])
                k = k.float().view(-1, 2)
                self.last_map = e.float().view(-1, 2, *e.shape[-2:])
                return M.slice_score(k).cpu().numpy().astype(float)
            return B.slice_scores(net, x).cpu().numpy().astype(float)

    def score_table(self, net, table):
        """Untouched slices of the cache."""
        if self.family == "twinstone":
            return T.score(net, T.Batches(D.Slices(table, False, enlarge=self.enlarge), 16))[0]
        return B.score(net, B.dataset(self.o["kind"], table, False))


def by_input(systems):
    """Groups of systems that are shown exactly the same pictures, so that these are prepared only once."""
    g = {}
    for s in systems:
        g.setdefault((s.windows, s.enlarge if s.windows else None), []).append(s)
    return list(g.values())


def score_five(systems, table, pictures=None, batch=16):
    """Scores of all five fold networks of every system on one table: {key: [5 arrays]}. Same numbers as System.score_table."""
    nets = {s.key: [s.load(k) for k in range(5)] for s in systems}
    ds = D.Slices(table, False, enlarge=systems[0].enlarge) if systems[0].windows else B.Whole(table, False, pictures=pictures)
    out = {s.key: [[] for _ in range(5)] for s in systems}
    for b in T.Batches(ds, batch):
        for s in systems:
            for k in range(5):
                out[s.key][k].append(s.score(nets[s.key][k], b["x"], b.get("support")))
    del nets
    torch.cuda.empty_cache()
    return {q: [np.concatenate(z) for z in v] for q, v in out.items()}


TWIN = [System(f"twinstone_{s}", f"TwinStone-Net-{s.upper()}", "twinstone", size=s, variant="full") for s in "lms"]
ABLATION = [System(f"twinstone_l_{v}", v, "twinstone", size="l", variant=v) for v in list(T.VARIANTS)[1:]]
STANDARD = [System(f"{n}_{k}", NICE[n] + (" (kidney windows)" if k == "kidneys" else ""), "standard", net=n, kind=k) for n, k in B.PLAN]
ALL = TWIN + STANDARD + ABLATION
