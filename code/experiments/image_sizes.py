"""Picture sizes and body widths of all original slices. Writes results/image_sizes.json.

  python image_sizes.py --originals <folder "Original" of the public release>
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

CODE = Path(__file__).resolve().parent.parent


def main(originals):
    sys.path.insert(0, str(CODE / "twinstone_net"))
    import data as D
    t = pd.read_csv(CODE / "data_lists/all_original_slices.csv")
    where = {p.name: p for p in Path(originals).rglob("*.jpg")}

    def size(f):
        g = D.read_gray(where[f])
        b = D.body_window(g)
        return g.shape[1], g.shape[0], b[2] - b[0]

    with ThreadPoolExecutor(12) as ex:
        t["w"], t["h"], t["body"] = zip(*ex.map(size, t.file))
    n = t.groupby(["w", "h"]).size().sort_values()
    span = lambda v: dict(median=float(v.median()), low=int(v.min()), high=int(v.max()))
    used = t[t.used == "yes"]
    out = dict(slices=len(t), sizes=len(n), most_common=[int(v) for v in n.index[-1]], most_common_slices=int(n.iloc[-1]), width=span(t.w), height=span(t.h),
               body_width={h: span(q.body) for h, q in used.groupby("hospital")} | {"all": span(used.body)})
    (CODE.parent / "results/image_sizes.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--originals", required=True)
    main(a.parse_args().originals)
