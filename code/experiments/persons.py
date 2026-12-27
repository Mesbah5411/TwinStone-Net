"""Which patient numbers belong to the same person? (ANALYSIS_PLAN.md, point 14)

  python persons.py --originals <folder "Original" of the public release>
  python persons.py --originals <folder> --hospitals      only: is any image shared between hospitals? (results/analysis/between_hospitals.json)

For every two patient numbers of one hospital, the most similar slices are aligned (affine, on soft tissue and fat) and
compared by the correlation of their fine structure. The same is done for the most similar pairs from different hospitals, for which
the direct comparison of all images (--hospitals) found no shared image. Numbers above CUT, a value that no pair from different hospitals reaches, are linked.
Writes same_person_pairs.csv and person_groups.csv in code/data_lists. No label and no network is used.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent.parent
LISTS = CODE / "data_lists"
CUT = 0.65
W, H = 256, 176


def person_of():
    """patient_key -> person group"""
    return pd.read_csv(LISTS / "person_groups.csv").set_index("patient_key").person_group


def ellipse(w, h):
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, h // 2), (int(w * .43), int(h * .42)), 0, 0, 360, 255, -1)
    return m


def likeness(a, b, mask, blur, wide, steps, kernel):
    m = np.eye(2, 3, dtype=np.float32)
    try:
        _, m = cv2.findTransformECC(a, b, m, cv2.MOTION_AFFINE, (3, *steps), mask, kernel)
    except cv2.error:
        return 0.0
    b = cv2.warpAffine(b, m, a.shape[::-1], flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
    if blur:
        a, b = (cv2.GaussianBlur(z, (0, 0), blur) for z in (a, b))
    a, b = (z - cv2.GaussianBlur(z, (0, 0), wide) for z in (a, b))
    return float(np.corrcoef(a[mask > 0], b[mask > 0])[0, 1])


def pictures(originals):
    """All original slices cut to the body: at 256 x 176, and the correlation of every two of them at 64 x 48."""
    sys.path.insert(0, str(CODE / "twinstone_net"))
    import data as D
    cv2.setNumThreads(1)
    t = pd.read_csv(LISTS / "all_original_slices.csv")
    where = {p.name: p for p in Path(originals).rglob("*.jpg")}

    def read(f):
        g = D.read_gray(where[f])
        x0, y0, x1, y1 = D.body_window(g)
        g = g[y0:y1, x0:x1]
        v = cv2.GaussianBlur(cv2.resize(g, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 0.8).ravel()
        return cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32), (v - v.mean()) / (v.std() + 1e-6) / np.sqrt(len(v))

    with ThreadPoolExecutor(12) as ex:
        big, vec = map(np.stack, zip(*ex.map(read, t.file)))
    return t, big, vec @ vec.T


def hospitals(originals):
    """Highest correlation of two images from different hospitals, and of each image with its best match under the same patient number."""
    t, _, near = pictures(originals)
    h, k = t.hospital.to_numpy(), t.patient_key.to_numpy()
    out = {f"{a}-{b}": float(near[np.ix_(h == a, h == b)].max()) for a, b in (("FA", "RA"), ("ME", "RA"), ("FA", "ME"))}
    same = np.where(k[:, None] == k[None], near, -1)
    np.fill_diagonal(same, -1)
    best = same.max(1)[same.max(1) > -1]
    out |= dict(images=len(t), same_number=dict(images=len(best), **{f"p{q}": float(np.percentile(best, q)) for q in (5, 25, 50, 75)}))
    (CODE.parent / "results/analysis/between_hospitals.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


def main(originals):
    t, big, near = pictures(originals)
    soft = np.clip(big, 40, 160)                              # soft tissue and fat, so that spine and stones do not decide
    half = np.stack([cv2.resize(cv2.GaussianBlur(z, (0, 0), 1), (W // 2, H // 2), interpolation=cv2.INTER_AREA) for z in soft])
    m1, m2 = ellipse(W, H), cv2.resize(ellipse(W, H), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
    rows, key = {k: q.index.to_numpy() for k, q in t.groupby("patient_key")}, sorted(t.patient_key.unique())

    def hospital(k):
        return k.split(":")[0]

    def compare(q):
        a, b = q
        c = near[np.ix_(rows[a], rows[b])].copy()
        tries = []
        for k in np.argsort(-c.ravel())[:3]:                  # the three most similar pictures, at full size
            i, j = rows[a][k // c.shape[1]], rows[b][k % c.shape[1]]
            tries.append((likeness(soft[i], soft[j], m1, 1.5, 12, (40, 1e-4), 5), i, j))
        for _ in range(9):                                    # nine pairs from different levels, at half size
            i, j = np.unravel_index(np.argmax(c), c.shape)
            if c[i, j] < -0.5:
                break
            tries.append((likeness(half[rows[a][i]], half[rows[b][j]], m2, 0, 6, (20, 1e-3), 3), rows[a][i], rows[b][j]))
            c[max(0, i - 1):i + 2, max(0, j - 1):j + 2] = -1
        v, i, j = max(tries)
        return dict(number_1=a, number_2=b, same_hospital=hospital(a) == hospital(b), likeness=v, slice_1=t.file[i], slice_2=t.file[j])

    todo = [(a, b) for x, a in enumerate(key) for b in key[x + 1:] if hospital(a) == hospital(b) or near[np.ix_(rows[a], rows[b])].max() > 0.84]
    with ThreadPoolExecutor(14) as ex:
        r = pd.DataFrame(list(ex.map(compare, todo)))
    old = t.groupby("patient_key").linked_group_all_numbers.first()
    r["linked_before"] = (r.number_1.map(old) == r.number_2.map(old)) & r.same_hospital
    other, open_ = r[~r.same_hospital], r[r.same_hospital & ~r.linked_before]
    new = open_[open_.likeness > CUT]
    print(len(other), "pairs from different hospitals, highest", round(other.likeness.max(), 3), "|", len(new), "new links, lowest", round(new.likeness.min(), 3),
          "| next below", round(open_[open_.likeness <= CUT].likeness.max(), 3))
    assert other.likeness.max() < CUT
    up = {k: k for k in key}

    def root(k):
        while up[k] != k:
            k = up[k]
        return k

    for _, q in t.groupby("linked_group_all_numbers"):
        for k in q.patient_key.unique():
            up[root(k)] = root(q.patient_key.iloc[0])
    for q in new.itertuples():
        up[root(q.number_1)] = root(q.number_2)
    members = {}
    for k in key:                                             # sorted, so a group is named after its first number
        members.setdefault(root(k), k)
    out = pd.DataFrame(dict(patient_key=key, person_group=[members[root(k)] for k in key]))
    print(len(out), "numbers,", out.person_group.nunique(), "person groups")
    new.sort_values("likeness", ascending=False).drop(columns=["same_hospital", "linked_before"]).round(4).to_csv(LISTS / "same_person_pairs.csv", index=False)
    out.to_csv(LISTS / "person_groups.csv", index=False)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--originals", required=True)
    a.add_argument("--hospitals", action="store_true")
    a = a.parse_args()
    (hospitals if a.hospitals else main)(a.originals)
