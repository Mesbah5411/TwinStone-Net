"""Learning curves of the primary network (size l), for the figure in the paper.

  python learning_curves.py            five folds, about one hour
  python learning_curves.py --try      one short epoch, to test the script

The training of the released weights saved only the training loss. This script repeats that training with the same, unchanged
code (train.fit), settings and seed, and scores two sets with the averaged weights after every epoch: the training slices of
the fold and its held-out slices, both without random changes. Nothing is chosen from these curves, no slice of Rania is
read, and the released weights stay as they are. Loss: binary cross-entropy. Accuracy: score above 0 (probability 0.5).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "twinstone_net"))
import data as D                                                            # noqa: E402
import train as T                                                           # noqa: E402

OUT = HERE / "runs_curves"
now = {}                                                                    # averaged weights and callback of the current run
Averaged, Plain = torch.optim.swa_utils.AveragedModel, T.Batches


class Keep(Averaged):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        now["ema"] = self


class Watched(Plain):
    """The training loader is the only one with drop_last. Its loop ends after the last step of an epoch."""

    def __iter__(self):
        yield from super().__iter__()
        if self.drop_last:
            now["after_epoch"]()


def measure(rows):
    z, _ = T.score(now["ema"].module, Plain(D.Slices(rows, False), 16))
    y = rows.label.to_numpy()
    return dict(loss=float(np.mean(np.logaddexp(0, z) - y * z)), accuracy=float(np.mean((z > 0) == (y == 1))))


def main(trial):
    torch.optim.swa_utils.AveragedModel, T.Batches = Keep, Watched
    table, fold = T.dev_table()
    assert set(table.hospital) == {"FA", "ME"}
    cfg = dict(T.CFG, **(dict(epochs=1, per_epoch=96) if trial else {}))
    fold = np.asarray(fold)
    for f in range(1 if trial else cfg["folds"]):
        folder = OUT / ("try" if trial else f"l_full_fold{f}")
        if (folder / "curve.csv").exists() and not trial:
            continue
        tr, va, rows = np.flatnonzero(fold != f), np.flatnonzero(fold == f), []

        def after_epoch():
            t = time.time()
            a, b = measure(table.iloc[tr]), measure(table.iloc[va])
            rows.append(dict(fold=f, epoch=len(rows) + 1, train_loss=a["loss"], train_accuracy=a["accuracy"], held_loss=b["loss"], held_accuracy=b["accuracy"]))
            print({k: round(v, 4) for k, v in rows[-1].items()}, "scoring took", round(time.time() - t, 1), "s", flush=True)
        now["after_epoch"] = after_epoch
        T.fit(table, tr, va, "l", "full", folder, cfg)
        pd.DataFrame(rows).to_csv(folder / "curve.csv", index=False)


if __name__ == "__main__":
    main("--try" in sys.argv)
