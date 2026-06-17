from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "runs" / "detect" / "towncentre_yolo11" / "weights" / "last.pt"))
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
    YOLO(str(checkpoint)).train(resume=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
