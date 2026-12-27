"""Every count of the data section, straight from the files. Writes results/dataset_counts.json.
"""
import json

import numpy as np
import pandas as pd

import systems as S
from systems import D, T


def main():
    t = D.load_table()
    names = pd.read_csv(D.YOLO_DIR / "whole_dataset/kidneys.csv").file      # one row per original slice of the release, no augmented copies
    a = pd.DataFrame([dict(patient=n.split("_")[0], hospital=n.split("_")[1], label=n.split("_")[3], name=n) for n in names])
    assert a.name.is_unique and set(t.file) <= set(a.name)
    a["patient"] = a.hospital + ":" + a.patient
    out = dict(originals=len(a), folders=int(a.patient.nunique()), folders_with_both_classes=int((a.groupby("patient").label.nunique() > 1).sum()),
               originals_by_hospital=a.hospital.value_counts().to_dict())
    t["sex"] = t.file.str.extract(r"_(M|F)_")[0]
    p = t.groupby("patient_key").agg(h=("hospital", "first"), y=("label", "max"), mean=("label", "mean"), sex=("sex", "first"), n=("file", "size"))
    assert p["mean"].isin([0, 1]).all()
    out["used"] = {h: dict(slices=int(len(q)), stone=int(q.label.sum()), patients=int(q.patient_key.nunique()), groups=int(q.group.nunique()),
                           stone_patients=int(p[p.h.eq(h)].y.sum()) if h != "all" else int(p.y.sum()),
                           men=int(((p.sex == "M") & (p.h.eq(h) | (h == "all"))).sum()), women=int(((p.sex == "F") & (p.h.eq(h) | (h == "all"))).sum()))
                   for h, q in [(h, t[t.hospital == h]) for h in D.HOSPITALS] + [("all", t)]}
    out["slices_per_patient"] = dict(median=float(p.n.median()), low=int(p.n.min()), high=int(p.n.max()))
    out["removed"] = {h: out["originals_by_hospital"][h] - out["used"][h]["slices"] for h in D.HOSPITALS}
    d, fold = T.dev_table()
    out["folds"] = [dict(slices=int((fold == k).sum()), stone=int(d.label[fold == k].sum()), patients=int(d.patient_key[fold == k].nunique()),
                         groups=int(d.group[fold == k].nunique())) for k in range(5)]
    src = pd.concat([t.box_source_side0, t.box_source_side1])
    out["windows"] = dict(all=len(src), detector=int((src == "detector").sum()), other=int((src != "detector").sum()))
    out["both_kidneys_found"] = {h: float(q.both_sides.mean()) for h, q in t.groupby("hospital")} | {"all": float(t.both_sides.mean())}
    body = np.array([D.body_window(D.read_gray(q)) for q in t.path[t.hospital != "RA"]])
    out["body_width_dev"] = dict(median=float(np.median(body[:, 2] - body[:, 0])), low=int((body[:, 2] - body[:, 0]).min()), high=int((body[:, 2] - body[:, 0]).max()))
    json.dump(out, open(S.OUT / "dataset_counts.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
