"""
Convert Oxford Town Centre .top annotations into a YOLO detection dataset.

Default settings extract a practical teaching subset rather than all frames:
about 600 annotated frames sampled every 5 frames from the first 3000 frames.
Increase --max-frames or decrease --frame-step for a longer training run.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "OxfordTownCentre"
OUT = ROOT / "data" / "processed" / "towncentre_yolo"
COLUMNS = [
    "person_id",
    "frame",
    "head_valid",
    "body_valid",
    "head_left",
    "head_top",
    "head_right",
    "head_bottom",
    "body_left",
    "body_top",
    "body_right",
    "body_bottom",
]


def read_top(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) != 12:
                continue
            rows.append([float(x.strip()) for x in row])
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["frame"] = df["frame"].astype(int)
    df["person_id"] = df["person_id"].astype(int)
    return df[df["body_valid"] == 1].copy()


def yolo_line(row: pd.Series, width: int, height: int) -> str | None:
    x1 = max(0.0, min(width - 1.0, row.body_left))
    y1 = max(0.0, min(height - 1.0, row.body_top))
    x2 = max(0.0, min(width - 1.0, row.body_right))
    y2 = max(0.0, min(height - 1.0, row.body_bottom))
    bw = x2 - x1
    bh = y2 - y1
    if bw < 2 or bh < 2:
        return None
    xc = x1 + bw / 2.0
    yc = y1 + bh / 2.0
    return f"0 {xc / width:.6f} {yc / height:.6f} {bw / width:.6f} {bh / height:.6f}"


def make_dirs() -> None:
    for split in ["train", "val", "test"]:
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame-step", type=int, default=5)
    parser.add_argument("--max-frame", type=int, default=3000)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.10)
    args = parser.parse_args()

    video_path = RAW / "TownCentreXVID.mp4"
    if not video_path.exists():
        video_path = RAW / "TownCentreXVID.avi"
    gt_path = RAW / "TownCentre-groundtruth.top"
    if not video_path.exists() or not gt_path.exists():
        raise FileNotFoundError("Run scripts/01_download_data.py or place the dataset files under data/raw/OxfordTownCentre")

    annotations = read_top(gt_path)
    selected_frames = sorted(
        frame for frame in annotations.frame.unique()
        if frame <= args.max_frame and frame % args.frame_step == 0
    )
    train_frames, holdout = train_test_split(selected_frames, test_size=args.val_size + args.test_size, random_state=42)
    val_relative = args.val_size / (args.val_size + args.test_size)
    val_frames, test_frames = train_test_split(holdout, test_size=1 - val_relative, random_state=42)
    split_by_frame = {frame: "train" for frame in train_frames}
    split_by_frame.update({frame: "val" for frame in val_frames})
    split_by_frame.update({frame: "test" for frame in test_frames})

    make_dirs()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    metadata = []
    for frame_no in tqdm(selected_frames, desc="Extracting frames"):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, image = cap.read()
        if not ok:
            continue
        split = split_by_frame[frame_no]
        stem = f"towncentre_{frame_no:06d}"
        img_path = OUT / "images" / split / f"{stem}.jpg"
        label_path = OUT / "labels" / split / f"{stem}.txt"
        frame_ann = annotations[annotations.frame == frame_no]
        lines = [line for _, row in frame_ann.iterrows() if (line := yolo_line(row, width, height))]
        if not lines:
            continue
        cv2.imwrite(str(img_path), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        label_path.write_text("\n".join(lines) + "\n")
        metadata.append({"frame": frame_no, "split": split, "objects": len(lines), "image": str(img_path)})

    cap.release()
    pd.DataFrame(metadata).to_csv(OUT / "metadata.csv", index=False)
    print(f"Created YOLO dataset at {OUT}")
    print(pd.DataFrame(metadata).groupby("split").agg(frames=("frame", "count"), boxes=("objects", "sum")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
