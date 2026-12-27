"""How small a stone does each system see? FA/ME slices without stones, scored only by the fold network that never saw them.

  python detection_limit.py check     geometry checks, no network
  python detection_limit.py score     every trained system (finished ones are skipped)

Two stone generators:
  soft   the generator used to train TwinStone-Net (data.insert_pair): round parts, soft edge, 70 to 260 grey levels above tissue
  other  never used in training: angular polygons, sharp edge with a dark rim (as after a sharp reconstruction kernel),
         a core that differs from the shell, and lower contrast (45 to 160 grey levels above tissue)
For both, the same place without the stone is also scored, so that false alarms and misses can be separated.
"""
import sys
import time

import cv2
import numpy as np
import pandas as pd

import systems as S
from systems import B, D, T

FOLDER = S.OUT / "detection_limit"
SIZES = (2, 3, 4, 5, 8, 32)
SEED = T.CFG["seed"]


# ---------------------------------------------------------------- second generator
def polygon(rng, diameter, canvas):
    up = 8
    n = int(rng.integers(5, 10))
    a = np.sort(rng.uniform(0, 2 * np.pi, n))
    r = diameter / 2 * rng.uniform(0.75, 1.2, n)
    c = canvas / 2 + rng.uniform(-0.5, 0.5, 2)
    p = np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)
    hull = cv2.convexHull((p * up).astype(np.float32))
    area = cv2.contourArea(hull) / up ** 2
    grow = np.sqrt(np.pi * diameter ** 2 / 4 / max(area, 1e-3))          # same area as a disc of this diameter
    q = ((hull[:, 0] / up - c) * grow + c) * up
    m = np.zeros((canvas * up, canvas * up), np.float32)
    cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1.0)
    return cv2.resize(m, (canvas, canvas), interpolation=cv2.INTER_AREA)


def insert_other(window, box, rng, diameter):
    """(with stone, untouched, mask). Position rule as in data.insert_pair, everything else different."""
    x0, y0, x1, y1 = box
    n = int(np.ceil(diameter * 1.6)) + 9
    base = window.astype(np.float32)
    smooth = cv2.GaussianBlur(base, (0, 0), 2.0)
    for _ in range(40):
        a, q = rng.uniform(0, 2 * np.pi), np.sqrt(rng.uniform(0, 1)) * 0.75
        cx = (x0 + x1) / 2 + q * np.cos(a) * (x1 - x0) / 2
        cy = (y0 + y1) / 2 + q * np.sin(a) * (y1 - y0) / 2
        l, t = int(round(cx - n / 2)), int(round(cy - n / 2))
        if l < 0 or t < 0 or l + n > D.RAW or t + n > D.RAW:
            continue
        here = smooth[t:t + n, l:l + n]
        if 25 < np.median(here) < 175 and here.max() < 205:
            break
    else:
        return None
    m = polygon(rng, diameter, n)
    rise = rng.uniform(45, 160)
    texture = 1.0
    if diameter >= 5:                                          # core and shell of different density
        d = cv2.distanceTransform((m > 0.5).astype(np.uint8), cv2.DIST_L2, 3)
        texture = 1 + rng.uniform(-0.35, 0.35) * (d / max(d.max(), 1e-3))
    add = rise * m * texture
    sharp = add + 0.6 * (add - cv2.GaussianBlur(add, (0, 0), 1.0))       # overshoot inside, dark rim outside
    stone = base.copy()
    stone[t:t + n, l:l + n] += sharp
    mask = np.zeros_like(base)
    mask[t:t + n, l:l + n] = m
    to8 = lambda z: np.clip(np.rint(z), 0, 255).astype(np.uint8)
    return to8(stone), window.copy(), mask


# ---------------------------------------------------------------- where each window sits in its slice
def positions(t):
    """Left and top of every kidney window, by the rule of data.build_cache. Checked against the cache."""
    f = S.OUT / "window_positions.npy"
    if f.exists():
        return np.load(f)
    n = len(t)
    body, boxes = np.empty((n, 4)), np.full((n, 2, 4), np.nan)
    px = np.load(D.CACHE / "windows.npy", mmap_mode="r")
    for i, r in enumerate(t.itertuples()):
        a, b, c, e = D.body_window(D.read_gray(r.path))
        body[i] = a, b, c, e
        found = [[getattr(r, f"k{j}_{c_}") for c_ in ("x0", "y0", "x1", "y1")] for j in (1, 2)]
        found = [q for q in found if np.isfinite(q).all()]
        if len(found) == 2 and not r.both_sides:
            found = []
        for q in found:
            boxes[i, int((q[0] + q[2]) / 2 > (a + c) / 2)] = q
    size = np.stack([body[:, 2] - body[:, 0], body[:, 3] - body[:, 1]] * 2, 1)
    origin = np.concatenate([body[:, :2]] * 2, 1)
    rel = (boxes - origin[:, None]) / size[:, None]
    typical = np.nanmedian(rel, axis=0)
    for i, p in enumerate(t.patient_key):
        for s in (0, 1):
            if not np.isfinite(rel[i, s, 0]):
                same = rel[(t.patient_key == p).to_numpy(), s]
                ok = np.isfinite(same[:, 0])
                rel[i, s] = np.median(same[ok], axis=0) if ok.any() else typical[s]
    boxes = rel * size[:, None] + origin[:, None]
    out = np.empty((n, 2, 2), int)
    for i, r in enumerate(t.itertuples()):
        g = cv2.copyMakeBorder(D.read_gray(r.path), D.RAW, D.RAW, D.RAW, D.RAW, cv2.BORDER_CONSTANT, value=0)
        for s in (0, 1):
            x0, y0, x1, y1 = boxes[i, s]
            cx, cy = (x0 + x1) / 2 + (1 if s == 0 else -1) * 0.15 * (x1 - x0), (y0 + y1) / 2
            l, u = round(cx) - D.RAW // 2, round(cy) - D.RAW // 2
            w = g[u + D.RAW:u + 2 * D.RAW, l + D.RAW:l + 2 * D.RAW]
            assert np.array_equal(w[:, ::-1] if s == 0 else w, px[i, s]), r.file
            out[i, s] = l, u
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, out)
    return out


class Inserted:
    """Item i = one stone-free slice, with a stone (part 'stone') or the matching stone-free twin (part 'plain')."""

    def __init__(self, table, pos, generator, diameter, part, system):
        self.t, self.pos, self.g, self.d, self.part, self.s = table, pos, generator, diameter, part, system
        self.row = table.index.to_numpy()
        self.px, self.box = np.load(D.CACHE / "windows.npy", mmap_mode="r"), np.load(D.CACHE / "boxes.npy")
        self.path = table.path.to_list()

    def __len__(self):
        return len(self.row)

    def make(self, i):
        """Same random numbers for every system, so every system sees the same stones."""
        r = int(self.row[i])
        w, b = [np.array(z) for z in self.px[r]], self.box[r]
        if self.g == "soft":
            rng = np.random.default_rng([SEED, r, 0])         # as in train.TwinOnly
            side = int(rng.integers(2))
            made = D.insert_pair(w[side], b[side], rng, self.d)
        else:
            rng = np.random.default_rng([977, r, self.d])
            side = int(rng.integers(2))
            made = insert_other(w[side], b[side], rng, self.d)
        return w, b, side, made

    def __getitem__(self, i):
        w, b, side, made = self.make(i)
        r = int(self.row[i])
        mask = np.zeros((D.RAW, D.RAW), np.float32)
        if made is not None:
            w[side], mask = made[0 if self.part == "stone" else 1], made[2]
        q = dict(ok=made is not None, side=side)
        if self.s.windows:
            q["x"] = np.stack([D.view(z, D.PLAIN, self.s.enlarge) for z in w])
            q["support"] = np.stack([np.stack(D.supports(b[k], D.PLAIN, self.s.enlarge)) for k in (0, 1)])
            q["mask"] = np.clip(255 * cv2.warpAffine(mask, D.matrix(D.PLAIN, self.s.enlarge), (D.OUT, D.OUT)), 0, 255).astype(np.uint8)
        else:
            g = D.read_gray(self.path[i])
            window = D.body_window(g)                         # taken before the stone goes in
            if made is not None:
                l, u = self.pos[r, side]
                big = cv2.copyMakeBorder(g, D.RAW, D.RAW, D.RAW, D.RAW, cv2.BORDER_CONSTANT, value=0)
                big[u + D.RAW:u + 2 * D.RAW, l + D.RAW:l + 2 * D.RAW] = w[side][:, ::-1] if side == 0 else w[side]
                g = big[D.RAW:-D.RAW, D.RAW:-D.RAW]
            q["x"] = B.whole(g, window)[None]
        return q


def pointing(system, b):
    """Is the highest evidence of the slice inside the inserted stone (or within one 4-pixel cell of it)?"""
    e = system.last_map.cpu().numpy()
    hit, right_side = [], []
    for j in range(len(e)):
        s, y, x = np.unravel_index(int(e[j].argmax()), e[j].shape)
        c = e.shape[-1]
        m = b["mask"][j].numpy().reshape(c, D.OUT // c, c, D.OUT // c).max((1, 3)) > 64
        m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8))
        right_side.append(s == int(b["side"][j]))
        hit.append(bool(right_side[-1] and m[y, x]))
    return hit, right_side


def score():
    FOLDER.mkdir(parents=True, exist_ok=True)
    t = D.load_table()
    pos = positions(t)
    d, fold = T.dev_table()
    todo = [s for s in S.ALL if s.ready() and not (FOLDER / f"{s.key}.csv").exists()]
    for same in S.by_input(todo):                             # systems that see the same pictures are scored together
        t0, rows, st = time.time(), {s.key: [] for s in same}, {s.key: s.settings() for s in same}
        for k in range(5):
            nets = {s.key: s.load(k) for s in same}           # only the fold network that never saw these patients
            sub = d[(fold == k) & (d.label == 0).to_numpy()]
            for gen in ("soft", "other"):
                for size in SIZES:
                    for part in ("stone", "plain"):
                        if gen == "other" and part == "plain" and size != SIZES[0]:
                            continue                          # the untouched slice is the same for every size
                        z, ok, points = {s.key: [] for s in same}, [], {s.key: [[], []] for s in same}
                        for b in T.Batches(Inserted(sub, pos, gen, size, part, same[0]), 16):
                            ok += b["ok"].tolist()
                            for s in same:
                                z[s.key].append(s.score(nets[s.key], b["x"], b.get("support")))
                                if s.family == "twinstone" and part == "stone":
                                    for q, v in zip(points[s.key], pointing(s, b)):
                                        q += v
                        for s in same:
                            q = st[s.key]
                            r = pd.DataFrame(dict(file=sub.file.to_numpy(), hospital=sub.hospital.to_numpy(), group=sub.group.to_numpy(), fold=k, generator=gen,
                                                  size=size, part=part, inserted=ok, logit=q["a"] * np.concatenate(z[s.key]) + q["b"]))
                            r["flag"] = (r.logit >= q["slice_cut"]).astype(int)
                            if points[s.key][0]:
                                r["pointed_at_stone"], r["right_kidney"] = (np.array(v, int) for v in points[s.key])
                            rows[s.key].append(r)
            print(time.strftime("%H:%M"), "fold", k, "done for", list(rows), f"{time.time() - t0:.0f} s", flush=True)
            del nets
            T.torch.cuda.empty_cache()
        for s in same:
            r = pd.concat(rows[s.key])
            r.to_csv(FOLDER / f"{s.key}.csv", index=False)
            q = r[(r.part == "stone") & r.inserted].groupby(["generator", "size"]).flag.mean().unstack().round(3)
            print(s.key, "\n", q.to_string(), flush=True)


def check():
    t = D.load_table()
    pos = positions(t)
    print("windows found at the same place in all", len(t), "slices")
    d, _ = T.dev_table()
    sub = d[d.label == 0]
    body = np.array([D.body_window(D.read_gray(p)) for p in d.path])
    print("body width in original pixels, median and range:", np.median(body[:, 2] - body[:, 0]), (body[:, 2] - body[:, 0]).min(), (body[:, 2] - body[:, 0]).max())
    whole, twin = S.STANDARD[0], S.TWIN[0]
    pics = []
    for i in range(3, len(sub), len(sub) // 6)[:6]:
        line = []
        for gen in ("soft", "other"):
            for size in (3, 8, 32):
                a = Inserted(sub, pos, gen, size, "stone", twin)
                w, b, side, made = a.make(i)
                x, y = [int(v) for v in np.unravel_index(made[2].argmax(), made[2].shape)[::-1]]
                x, y = np.clip([x, y], 40, D.RAW - 40)
                line.append(cv2.resize(made[0][y - 40:y + 40, x - 40:x + 40], (200, 200), interpolation=cv2.INTER_NEAREST))
        p = Inserted(sub, pos, "soft", 8, "stone", whole)[i]["x"][0].astype(int)
        q = B.whole(D.read_gray(sub.path.iloc[i])).astype(int)
        print(sub.file.iloc[i], "whole slice: share of changed pixels", round(float((p != q).mean()), 5), "largest change", int(np.abs(p - q).max()))
        pics.append(np.hstack(line))
    cv2.imwrite(sys.argv[2], np.vstack(pics))


if __name__ == "__main__":
    check() if sys.argv[1] == "check" else score()
