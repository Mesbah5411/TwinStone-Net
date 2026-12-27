"""Train the final kidney detector, using only images whose boxes a person has checked.
Run 2_train.bat, or:  python train.py
Draft boxes are never used here. The RA hospital is never used here either."""
import argparse
import json
from pathlib import Path

from common import HERE, IMGSZ, checked_images, predict, score, truths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(HERE / "yolo11s.pt"), help="pretrained start, e.g. yolo26s.pt (downloads)")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--min-train", type=int, default=100)
    ap.add_argument("--min-val", type=int, default=30)
    ap.add_argument("--name", default="kidney_final")
    ap.add_argument("--project", default=str(HERE / "runs"))
    a = ap.parse_args()

    images = {s: checked_images(s) for s in ("train", "val")}
    for s, need in (("train", a.min_train), ("val", a.min_val)):
        print(f"{s}: {len(images[s])} checked images")
        if len(images[s]) < need:
            raise SystemExit(f"Need at least {need} checked {s} images first. Open 1_check_boxes.bat.")
    patients = {s: {p.stem.split("_")[0] for p in v} for s, v in images.items()}
    assert not patients["train"] & patients["val"], "a patient is in both train and val"
    assert not any("_RA_" in p.name for v in images.values() for p in v), "RA must stay out of training"

    project = Path(a.project)
    project.mkdir(parents=True, exist_ok=True)
    for s, v in images.items():
        (project / f"{s}.txt").write_text("\n".join(p.as_posix() for p in v), encoding="utf-8")
    data = project / "data.yaml"
    data.write_text(f"path: {project.as_posix()}\ntrain: train.txt\nval: val.txt\nnames:\n  0: kidney\n", encoding="utf-8")

    from ultralytics import YOLO
    model = YOLO(a.weights)
    model.train(data=str(data), imgsz=IMGSZ, epochs=a.epochs, patience=40, batch=16, workers=4, seed=0,
                degrees=10, flipud=0.0, fliplr=0.5, scale=0.4, translate=0.1,
                hsv_h=0.0, hsv_s=0.0, hsv_v=0.2, mosaic=0.5, close_mosaic=20,
                project=str(project), name=a.name)
    run = Path(model.trainer.save_dir)

    # Confidence threshold, chosen on validation only: miss as few kidneys as
    # possible, then make as few false boxes as possible.
    best = YOLO(str(run / "weights" / "best.pt"))
    preds, gts = predict(best, images["val"]), truths(images["val"])
    options = [(c / 100, score(preds, gts, c / 100)) for c in range(5, 95, 5)]
    conf, result = max(options, key=lambda o: (o[1]["found"], -o[1]["false_boxes"], o[0]))
    (run / "settings.json").write_text(json.dumps(dict(conf=conf, imgsz=IMGSZ, validation=result), indent=1))
    print(f"\nModel: {run / 'weights' / 'best.pt'}\nConfidence threshold: {conf}\nValidation: {json.dumps(result, indent=1)}")


if __name__ == "__main__":
    main()
