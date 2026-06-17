from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "OxfordTownCentre"
OUT = ROOT / "outputs" / "kalman_filter_demo.mp4"
COLUMNS = [
    "person_id", "frame", "head_valid", "body_valid",
    "head_left", "head_top", "head_right", "head_bottom",
    "body_left", "body_top", "body_right", "body_bottom",
]


def load_annotations(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=COLUMNS)
    df = df[df.body_valid == 1].copy()
    df["cx"] = (df.body_left + df.body_right) / 2
    df["cy"] = (df.body_top + df.body_bottom) / 2
    return df


def create_filter(x: float, y: float) -> cv2.KalmanFilter:
    kf = cv2.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 6.0
    kf.statePre = np.array([[x], [y], [0], [0]], np.float32)
    kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
    return kf


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--person-id", type=int, default=None, help="Leave empty to select a long visible track.")
    parser.add_argument("--max-frames", type=int, default=450)
    args = parser.parse_args()

    video = RAW / "TownCentreXVID.mp4"
    if not video.exists():
        video = RAW / "TownCentreXVID.avi"
    gt = RAW / "TownCentre-groundtruth.top"
    if not video.exists() or not gt.exists():
        raise FileNotFoundError("Download the dataset first.")

    df = load_annotations(gt)
    if args.person_id is None:
        args.person_id = int(df.groupby("person_id").frame.count().sort_values(ascending=False).index[0])
    track = df[df.person_id == args.person_id].sort_values("frame")
    first = track.iloc[0]
    kf = create_filter(first.cx, first.cy)
    points = defaultdict(list)

    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(first.frame))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    rows = {int(row.frame): row for _, row in track.iterrows()}

    for _ in range(args.max_frames):
        frame_no = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        ok, image = cap.read()
        if not ok:
            break
        pred = kf.predict()
        px, py = int(pred[0, 0]), int(pred[1, 0])
        points["prediction"].append((px, py))
        if frame_no in rows:
            row = rows[frame_no]
            measurement = np.array([[np.float32(row.cx)], [np.float32(row.cy)]])
            corrected = kf.correct(measurement)
            mx, my = int(row.cx), int(row.cy)
            cx, cy = int(corrected[0, 0]), int(corrected[1, 0])
            points["measurement"].append((mx, my))
            points["corrected"].append((cx, cy))
            cv2.rectangle(image, (int(row.body_left), int(row.body_top)), (int(row.body_right), int(row.body_bottom)), (0, 255, 0), 2)
            cv2.circle(image, (mx, my), 5, (0, 255, 0), -1)
        cv2.circle(image, (px, py), 5, (0, 0, 255), -1)
        for name, color in [("prediction", (0, 0, 255)), ("measurement", (0, 255, 0)), ("corrected", (255, 0, 0))]:
            for p1, p2 in zip(points[name], points[name][1:]):
                cv2.line(image, p1, p2, color, 2)
        cv2.putText(image, "green=measurement red=prediction blue=corrected", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(image)

    cap.release()
    writer.release()
    print(f"Saved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
