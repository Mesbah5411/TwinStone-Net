"""Rebuild the prepared data of the paper from the public collection. Start here with a fresh copy of the code.

  python prepare_data.py --originals "<folder of the release>/Original"

Download: Mendeley Data, doi 10.17632/fwhytt5mzd.2. Only the 3,364 original slices are needed, not the augmented copies.
data_lists/all_original_slices.csv names every original slice, whether it was used, the reason if not, its fold, and the SHA-256
value of the file. The script finds each used slice by its name, checks the SHA-256 value, and cuts the kidney windows
with the unchanged code of twinstone_net/data.py. The kidney boxes are read from kidney_detector/whole_dataset/kidneys.csv.
Last, it compares the result with the SHA-256 value of the windows that were used in the paper.
"""
import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "twinstone_net"))
import numpy as np                                                          # noqa: E402
import pandas as pd                                                         # noqa: E402

import data as D                                                            # noqa: E402

LIST = HERE / "data_lists/all_original_slices.csv"
BOXES = HERE / "kidney_detector/whole_dataset/kidneys.csv"
WINDOWS_SHA256 = "9f42aeb6f1dac65108fc9ecccf63bf9edbf8216a0cc1eebcfd4a0d53c65bb3a4"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 24), b""):
            h.update(part)
    return h.hexdigest()


def find(originals, rows):
    """Full path of every listed slice, after checking that the file is the one used in the paper."""
    place = {p.name: p for p in Path(originals).rglob("*.jpg")}
    missing = [f for f in rows.file if f not in place]
    if missing:
        raise SystemExit(f"{len(missing)} slices were not found in {originals}, for example {missing[:3]}")
    paths = [str(place[f]) for f in rows.file]
    wrong = [p for p, h in zip(paths, rows.file_sha256) if sha256(p) != h]
    if wrong:
        raise SystemExit(f"{len(wrong)} files differ from those of the paper, for example {wrong[:3]}")
    return paths


def table(originals, keep):
    """The table that data.build_table makes on the computer of the authors, from the released list."""
    a = pd.read_csv(LIST)
    a = a[keep(a)].reset_index(drop=True)
    d = pd.DataFrame(dict(path=find(originals, a), hospital=a.hospital, patient_key=a.patient_key, split_group=a.split_group, label=a.label, file=a.file,
                          group=a.linked_group.fillna(a.linked_group_all_numbers)))
    k = pd.read_csv(BOXES).set_index("file").loc[d.file]
    for n in (1, 2):
        for c in ("x0", "y0", "x1", "y1"):
            d[f"k{n}_{c}"] = k[f"k{n}_{c}"].to_numpy()
    d["kidneys_found"] = k.kidneys_found.to_numpy()
    d["both_sides"] = k.crop.eq("kidneys").to_numpy()
    return d.sort_values("file").reset_index(drop=True)


def build(originals, keep, cache):
    D.CACHE, D.build_table = Path(cache), lambda: table(originals, keep)
    D.build_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--originals", required=True)
    a = ap.parse_args()
    build(a.originals, lambda q: q.used.eq("yes"), D.CACHE)
    same = sha256(D.CACHE / "windows.npy") == WINDOWS_SHA256
    print("slices:", len(pd.read_csv(D.CACHE / "slices.csv")), "| kidney windows identical to those of the paper:", same)
    if not same:
        print("Another version of OpenCV can decode or cut the pictures slightly differently. The paper used", "OpenCV 5.0.0")
