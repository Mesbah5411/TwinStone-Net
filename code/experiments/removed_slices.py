"""The 102 Rania slices that were left out of the study (ANALYSIS_PLAN.md, point 10), scored once by the locked network.

  python removed_slices.py --originals "<folder of the release>/Original"

They belong to patient numbers that are a further number of an already used patient. Same detector boxes, windows, weights, and settings.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "twinstone_net"), str(HERE.parent)]
import pandas as pd                                                         # noqa: E402

import data as D                                                            # noqa: E402
import prepare_data as P                                                    # noqa: E402
import train as T                                                           # noqa: E402

OUT = HERE.parent.parent / "results/external/removed_slices.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--originals", required=True)
    a = ap.parse_args()
    if OUT.exists():
        raise SystemExit("Already scored.")
    P.build(a.originals, lambda q: q.hospital.eq("RA") & q.used.eq("no"), HERE / "cache_removed")
    t = pd.read_csv(D.CACHE / "slices.csv")
    assert len(t) == 102 and set(t.hospital) == {"RA"}
    print("window positions from:", pd.concat([t.box_source_side0, t.box_source_side1]).value_counts().to_dict())
    k = T.locked()
    out = T.average_of_folds("main", t, k["size"], k["settings"], k["cfg"]).drop(columns="path")
    out.to_csv(OUT, index=False)
    with open(OUT.parent / "access_log.csv", "a", encoding="utf-8") as g:
        g.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},removed_slices\n")
    used = pd.read_csv(T.RUNS / "Rania_predictions.csv")
    r = {}
    for name, d in (("removed", out), ("all", pd.concat([used, out]))):
        r[name] = dict(n=len(d), FP=int(((d.flag == 1) & (d.label == 0)).sum()), FN=int(((d.flag == 0) & (d.label == 1)).sum()), stone=int(d.label.sum()), patients=int(d.patient_key.nunique()))
        r[name]["accuracy"] = 1 - (r[name]["FP"] + r[name]["FN"]) / len(d)
    json.dump(r, open(OUT.parent.parent / "analysis/removed_slices.json", "w"), indent=1)
    print(json.dumps(r, indent=1))
    print(out[out.flag != out.label][["file", "label", "logit"]].to_string())


if __name__ == "__main__":
    main()
