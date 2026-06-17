from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort
from tqdm import tqdm
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(ROOT / "runs" / "detect" / "towncentre_yolo11" / "weights" / "best.pt"))
    parser.add_argument("--source", default=str(ROOT / "data" / "raw" / "OxfordTownCentre" / "TownCentreXVID.mp4"))
    parser.add_argument("--output", default=str(ROOT / "outputs" / "deepsort_tracking.mp4"))
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--max-age", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=450, help="Limit frames for classroom demos. Use 0 for full video.")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--device", default=None, help="Examples: cpu, mps, 0")
    args = parser.parse_args()

    source = Path(args.source)
    if not source.exists() and source.suffix == ".mp4":
        source = source.with_suffix(".avi")
    weights = Path(args.weights)
    if not weights.exists():
        fallback = ROOT / "yolo11n.pt"
        print(f"Custom weights not found at {weights}. Using pretrained fallback: {fallback}")
        weights = fallback

    print("Loading YOLO model...")
    model = YOLO(str(weights))
    print("Loading Deep SORT tracker...")
    tracker = DeepSort(max_age=args.max_age, n_init=3, nms_max_overlap=0.7, embedder_gpu=False)

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output}")

    if args.start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    remaining = max(0, total_frames - args.start_frame) if total_frames else 0
    frames_to_process = remaining if args.max_frames == 0 else min(args.max_frames, remaining or args.max_frames)

    print(f"Processing {frames_to_process} frame(s). Output: {output}")
    for _ in tqdm(range(frames_to_process), desc="YOLO + Deep SORT"):
        ok, frame = cap.read()
        if not ok:
            break
        predict_args = {"source": frame, "conf": args.conf, "verbose": False}
        if args.device:
            predict_args["device"] = args.device
        result = model.predict(**predict_args)[0]
        detections = []
        for box in result.boxes:
            cls = int(box.cls[0])
            if cls != 0:
                continue
            x1, y1, x2, y2 = map(float, box.xyxy[0])
            detections.append(([x1, y1, x2 - x1, y2 - y1], float(box.conf[0]), "person"))
        tracks = tracker.update_tracks(detections, frame=frame)
        for track in tracks:
            if not track.is_confirmed():
                continue
            x1, y1, x2, y2 = map(int, track.to_ltrb())
            tid = track.track_id
            cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 220, 255), 2)
            cv2.putText(frame, f"ID {tid}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 220, 255), 2)
        writer.write(frame)

    cap.release()
    writer.release()
    print(f"Saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
