from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "towncentre_yolo"
OUT = ROOT / "outputs" / "annotation_previews"


def draw_yolo(image_path: Path, label_path: Path, output_path: Path) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        return
    h, w = image.shape[:2]
    for line in label_path.read_text().splitlines():
        _, xc, yc, bw, bh = map(float, line.split())
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)
        cv2.rectangle(image, (x1, y1), (x2, y2), (30, 220, 30), 2)
        cv2.putText(image, "person", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 220, 30), 2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()

    images = sorted((DATA / "images" / args.split).glob("*.jpg"))
    if not images:
        raise FileNotFoundError("Prepare the YOLO dataset first with scripts/02_prepare_yolo_dataset.py")
    for image_path in random.sample(images, k=min(args.count, len(images))):
        label_path = DATA / "labels" / args.split / f"{image_path.stem}.txt"
        draw_yolo(image_path, label_path, OUT / args.split / image_path.name)
    print(f"Saved previews to {OUT / args.split}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
