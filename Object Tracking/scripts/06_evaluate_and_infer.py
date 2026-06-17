from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "processed" / "towncentre_yolo"


def absolute_dataset_yaml() -> Path:
    missing = [
        path for path in [
            DATASET / "images" / "val",
            DATASET / "labels" / "val",
        ]
        if not path.exists()
    ]
    if missing:
        missing_text = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "YOLO dataset is not prepared yet. Run:\n"
            "  python scripts/02_prepare_yolo_dataset.py --frame-step 5 --max-frame 3000\n\n"
            f"Missing:\n{missing_text}"
        )
    output = ROOT / "outputs" / "towncentre_absolute.yaml"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(
            [
                f"path: {DATASET.as_posix()}",
                "train: images/train",
                "val: images/val",
                "test: images/test",
                "",
                "names:",
                "  0: person",
                "",
            ]
        )
    )
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(ROOT / "runs" / "detect" / "towncentre_yolo11" / "weights" / "best.pt"))
    parser.add_argument("--source", default=str(ROOT / "data" / "raw" / "OxfordTownCentre" / "TownCentreXVID.mp4"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    source = Path(args.source)
    if not source.exists() and source.suffix == ".mp4":
        source = source.with_suffix(".avi")
    model = YOLO(args.weights)
    val_args = {"data": str(absolute_dataset_yaml()), "project": str(ROOT / "runs" / "val"), "name": "towncentre_eval", "exist_ok": True}
    pred_args = {"source": str(source), "conf": args.conf, "save": True, "project": str(ROOT / "runs" / "predict"), "name": "towncentre_video", "exist_ok": True}
    if args.device:
        val_args["device"] = args.device
        pred_args["device"] = args.device
    metrics = model.val(**val_args)
    print(metrics)
    model.predict(**pred_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
