from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "processed" / "towncentre_yolo"


def absolute_dataset_yaml() -> Path:
    """Create a dataset YAML that Ultralytics cannot resolve against old global settings."""
    missing = [
        path for path in [
            DATASET / "images" / "train",
            DATASET / "images" / "val",
            DATASET / "labels" / "train",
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


def validate_labels() -> None:
    bad_lines = []
    for label_file in DATASET.glob("labels/**/*.txt"):
        for line_no, line in enumerate(label_file.read_text().splitlines(), start=1):
            parts = line.split()
            if len(parts) != 5:
                bad_lines.append(f"{label_file}:{line_no} expected 5 values")
                continue
            cls, *values = parts
            if cls != "0":
                bad_lines.append(f"{label_file}:{line_no} invalid class id {cls}")
            try:
                coords = [float(value) for value in values]
            except ValueError:
                bad_lines.append(f"{label_file}:{line_no} non-numeric coordinate")
                continue
            if not all(0.0 <= coord <= 1.0 for coord in coords):
                bad_lines.append(f"{label_file}:{line_no} coordinate outside 0..1")
            if coords[2] <= 0.0 or coords[3] <= 0.0:
                bad_lines.append(f"{label_file}:{line_no} non-positive width/height")
    if bad_lines:
        preview = "\n".join(bad_lines[:20])
        raise ValueError(f"Invalid YOLO labels found:\n{preview}")


def apply_mps_safe_settings(args: argparse.Namespace, train_args: dict) -> None:
    if args.device != "mps" or args.allow_risky_mps:
        return
    changed = []
    if args.imgsz > 640:
        train_args["imgsz"] = 640
        changed.append("--imgsz 640")
    if args.batch > 2:
        train_args["batch"] = 2
        changed.append("--batch 2")
    train_args.update(
        {
            "amp": False,
            "mosaic": 0.0,
            "close_mosaic": 0,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "deterministic": False,
        }
    )
    changed.extend(["amp=False", "mosaic=0.0", "deterministic=False"])
    print("MPS-safe mode enabled to avoid Apple GPU loss-assignment crashes:")
    print("  " + ", ".join(changed))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo11n.pt", help="Use yolo11n.pt for class speed; yolo11s.pt for better accuracy.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default=None, help="Examples: cpu, mps, 0")
    parser.add_argument("--allow-risky-mps", action="store_true", help="Keep large MPS batches and mosaic augmentation.")
    args = parser.parse_args()

    validate_labels()
    model = YOLO(args.model)
    train_args = {
        "data": str(absolute_dataset_yaml()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str(ROOT / "runs" / "detect"),
        "name": "towncentre_yolo11",
        "exist_ok": True,
        "workers": 0,
        "patience": 8,
    }
    if args.device:
        train_args["device"] = args.device
    apply_mps_safe_settings(args, train_args)
    model.train(**train_args)
    print("Best checkpoint: runs/detect/towncentre_yolo11/weights/best.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
