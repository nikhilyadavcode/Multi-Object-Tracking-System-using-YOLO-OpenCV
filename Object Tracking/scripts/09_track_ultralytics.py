from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(ROOT / "runs" / "detect" / "towncentre_yolo11" / "weights" / "best.pt"))
    parser.add_argument("--source", default=str(ROOT / "data" / "raw" / "OxfordTownCentre" / "TownCentreXVID.mp4"))
    parser.add_argument("--tracker", default="bytetrack.yaml", choices=["bytetrack.yaml", "botsort.yaml"])
    parser.add_argument("--conf", type=float, default=0.30)
    args = parser.parse_args()

    source = Path(args.source)
    if not source.exists() and source.suffix == ".mp4":
        source = source.with_suffix(".avi")
    model = YOLO(args.weights)
    model.track(
        source=str(source),
        tracker=args.tracker,
        conf=args.conf,
        save=True,
        project=str(ROOT / "runs" / "track"),
        name=f"towncentre_{args.tracker.split('.')[0]}",
        exist_ok=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
