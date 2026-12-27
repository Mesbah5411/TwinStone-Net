"""Final test on the RA hospital. Run it once, after training is finished.
python test_ra.py runs/kidney_final"""
import json
import sys
from pathlib import Path

from common import HERE, IMGSZ, checked_images, predict, score, truths

if __name__ == "__main__":
    from ultralytics import YOLO
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs" / "kidney_final"
    total = len(list((HERE / "images" / "test").glob("*.jpg")))
    images = checked_images("test")
    if not images:
        raise SystemExit("No RA images checked yet. Open 1_check_boxes.bat and choose Test (RA).")
    if len(images) < total:
        print(f"Warning: only {len(images)} of {total} RA images are checked. Finish them before reporting.")
    conf = json.loads((run / "settings.json").read_text())["conf"]
    model = YOLO(str(run / "weights" / "best.pt"))
    result = dict(conf=conf, **score(predict(model, images), truths(images), conf))

    lst, data = run / "test.txt", run / "test.yaml"
    lst.write_text("\n".join(p.as_posix() for p in images), encoding="utf-8")
    data.write_text(f"path: {run.resolve().as_posix()}\ntrain: test.txt\nval: test.txt\ntest: test.txt\nnames:\n  0: kidney\n", encoding="utf-8")
    m = model.val(data=str(data), split="test", imgsz=IMGSZ, workers=0, plots=False, verbose=False,
                  project=str(run.resolve()), name="ra_val", exist_ok=True)
    result.update(mAP50=float(m.box.map50), mAP50_95=float(m.box.map))
    (run / "ra_test.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
