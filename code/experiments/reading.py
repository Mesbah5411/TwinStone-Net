"""Blinded reading by radiologists: read the filled Word form and compare it with the labels and the saved answers of the network.

  python reading.py --form <filled form.docx> --key <answer_key.csv>     writes results/reading/answers.csv, then the summary
  python reading.py                                                      only the summary, from answers.csv

The form is only read. Word may store a box as plain text, so the boxes are taken from the text of each line.
"""
import argparse
import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS, OUT = ROOT / "code/twinstone_net/runs", ROOT / "results/reading"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
QUESTIONS = {"Stone in a kidney": "stone", "Side in the picture": "side", "Largest stone looks": "size", "Sure (1": "sure"}


def form(path):
    text = lambda p: "".join((e.text or "") if e.tag == W + "t" else " " if e.tag == W + "tab" else "" for e in p.iter())
    rows, now = {}, None
    for line in map(text, ElementTree.fromstring(zipfile.ZipFile(path).read("word/document.xml")).iter(W + "p")):
        m = re.match(r"Case (\d{3})", line)
        if m:
            now = rows.setdefault(int(m[1]), {})
        elif now is not None:
            for q, k in QUESTIONS.items():
                if q in line:
                    now[k] = "/".join(re.findall("\u2612\\s*(\\w+)", line))
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("case").reset_index()


def write(a):
    f, key = form(a.form), pd.read_csv(a.key)
    key["case"] = key.case.str[5:].astype(int)
    held = pd.concat([pd.read_csv(RUNS / f"main/l_full_fold{i}/held_out.csv") for i in range(5)]).set_index("file")
    rania = pd.read_csv(RUNS / "Rania_predictions.csv").set_index("file")
    left_out = pd.concat([pd.read_csv(RUNS / f"{h}_predictions.csv") for h in ("FA", "ME")]).set_index("file")
    s = json.loads((RUNS / "locked.json").read_text())["settings"]
    rows = []
    for r in key.merge(f, on="case", validate="one_to_one").itertuples():
        if r.hospital == "RA":
            test, q = "outside hospital", rania.loc[r.file]
            net = int(q.flag)
        else:
            test, q = "held-out fold", held.loc[r.file]
            net = int(s["a"] * q.score + s["b"] >= s["slice_cut"])
            if r.role == "model wrong" and net == r.label:     # wrong only when its whole hospital was left out of training
                test, q = "hospital left out", left_out.loc[r.file]
                net = int(q.flag)
        assert (net != r.label) == (r.role == "model wrong"), r.case
        rows.append(dict(case=r.case, file=r.file, hospital=r.hospital, label=r.label, test=test, network=net, network_side="left" if q.kidney0 > q.kidney1 else "right",
                         readers_stone=r.stone, readers_side=r.side, readers_size=r.size, readers_sure=r.sure))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "answers.csv", index=False)


def summary():
    d = pd.read_csv(OUT / "answers.csv", dtype={"readers_sure": str})
    assert len(d) == 70 and d.readers_stone.isin(["yes", "no", "unsure"]).all()
    wrong = d.network != d.label
    says = d.readers_stone.map({"yes": 1, "no": 0})
    groups = {"dev_FP": wrong & d.test.eq("held-out fold"), "left_out_FP": wrong & d.test.eq("hospital left out"), "ra_FN": wrong & d.hospital.eq("RA") & d.label.eq(1),
              "ra_FP": wrong & d.hospital.eq("RA") & d.label.eq(0), "right_stone": ~wrong & d.label.eq(1), "right_plain": ~wrong & d.label.eq(0)}
    assert sum(g.sum() for g in groups.values()) == 70 and d.label[groups["dev_FP"] | groups["left_out_FP"]].eq(0).all()
    o = {k: dict(n=int(g.sum())) | {a: int(d.readers_stone[g].eq(a).sum()) for a in ("yes", "unsure", "no")} for k, g in groups.items()}
    seen = d.readers_stone.isin(["yes", "unsure"])
    one = seen & d.readers_side.isin(["left", "right"])
    o["all"] = dict(n=70, yes=int(d.readers_stone.eq("yes").sum()), unsure=int(d.readers_stone.eq("unsure").sum()), no=int(d.readers_stone.eq("no").sum()),
                    as_label=int((says == d.label).sum()), against_label=int((says == 1 - d.label).sum()), patients=int(d.file.str[:7].nunique()))
    o["side"] = dict(named=int(one.sum()), same=int((d.readers_side == d.network_side)[one].sum()), dev_FP_named=int((one & groups["dev_FP"]).sum()),
                     dev_FP_same=int(((d.readers_side == d.network_side) & one & groups["dev_FP"]).sum()))
    o["size_in_errors"] = d.readers_size[seen & wrong].value_counts().to_dict()
    (OUT / "summary.json").write_text(json.dumps(o, indent=1))
    print(json.dumps(o, indent=1))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--form")
    a.add_argument("--key")
    a = a.parse_args()
    if a.form:
        write(a)
    summary()
