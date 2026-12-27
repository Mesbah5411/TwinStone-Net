"""Score the finished detector on the extra random slices you boxed (images/check).
The slices were picked at random, not by how well the model did on them.
None of these patients was used for training. The model is not changed here."""
import csv
import json

from common import HERE, checked_images, predict, score, truths

if __name__ == "__main__":
    from ultralytics import YOLO
    run = HERE / "runs" / "kidney_final"
    conf = json.loads((run / "settings.json").read_text())["conf"]
    total = len(list((HERE / "images" / "check").glob("*.jpg")))
    images = checked_images("check")
    print(f"{len(images)} of {total} slices checked")
    if len(images) < total:
        raise SystemExit("Finish all slices first, so the result is not based on a part you chose.")
    with open(HERE / "whole_dataset" / "kidneys.csv", encoding="utf-8") as f:
        two = {r["file"] for r in csv.DictReader(f) if r["crop"] == "kidneys"}
    data = list(zip(images, predict(YOLO(str(run / "weights" / "best.pt")), images), truths(images)))
    result = {}
    for hosp in ("RA", "FA", "ME"):
        for name, keep in (("all slices", lambda p: True), ("two-kidney slices only", lambda p: p.name in two)):
            part = [d for d in data if f"_{hosp}_" in d[0].name and keep(d[0])]
            s = result[f"{hosp}, {name}"] = score([d[1] for d in part], [d[2] for d in part], conf)
            print(f"{hosp}, {name}: {s['images']} slices, found {s['found']} of {s['kidneys']} kidneys "
                  f"({100 * s['recall']:.1f}%), {s['false_boxes']} false boxes")
    (run / "extra_check.json").write_text(json.dumps(result, indent=1))
