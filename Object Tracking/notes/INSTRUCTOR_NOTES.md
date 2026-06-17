# Object Tracking With a Custom Dataset: 3-Hour Instructor Notes

## Teaching Goal

By the end of the class, learners should be able to explain and run a complete object-tracking pipeline:

1. Select a real video dataset.
2. Understand annotation formats and convert them to YOLO format.
3. Register the dataset with a training configuration.
4. Select a pretrained YOLO model from the model zoo.
5. Train, stop, resume, evaluate, and run inference.
6. Explain why detection alone is not tracking.
7. Combine YOLO detections with Kalman filtering and Deep SORT.

## Dataset Choice

Use Oxford Town Centre. It is a real surveillance-style pedestrian dataset with a 5-minute video and per-frame person bounding boxes. It is small enough for a classroom but not a toy dataset: it contains crowded scenes, occlusion, small objects, perspective distortion, identity continuity, and real annotation imperfections.

Classroom ethics note: the dataset has known privacy concerns because it was collected from public CCTV. Use it only for education/research, avoid face recognition use cases, and explicitly discuss consent, surveillance, dataset provenance, and licensing uncertainty.

Primary references:

- Academic Torrents dataset page: https://academictorrents.com/details/35e83806d9362a57be736f370c821960eb2f2a01
- Papers With Code summary: https://paperswithcode.com/dataset/oxford-town-center
- Ultralytics docs: https://docs.ultralytics.com/

## Suggested 3-Hour Flow

### 0:00-0:15 - Object Tracking Overview

Start with this distinction:

- Detection: "Where is each person in this frame?"
- Tracking: "Which person is the same person across frames?"
- Tracking needs detection, motion prediction, data association, and identity management.

Show the class agenda:

- Our custom dataset
- Doing annotations or labeling data
- Registering dataset for training
- Selection of pretrained model from model zoo
- Start training
- Stop or resume training
- Inferencing with the custom trained model
- Evaluating the model
- Kalman filter
- Data preprocessing
- YOLO for detection
- Preparing Deep SORT with YOLO
- Combining pipelines for tracking and detection

### 0:15-0:35 - Dataset and Annotation Format

Open `data/raw/OxfordTownCentre/TownCentre-groundtruth.top`.

Explain the `.top` columns:

```text
personNumber, frameNumber, headValid, bodyValid,
headLeft, headTop, headRight, headBottom,
bodyLeft, bodyTop, bodyRight, bodyBottom
```

Important teaching point: raw annotations rarely arrive in the exact format expected by a model. The practical skill is conversion.

### 0:35-1:00 - Data Preprocessing and YOLO Registration

Run:

```bash
python scripts/02_prepare_yolo_dataset.py --frame-step 5 --max-frame 3000
python scripts/03_preview_annotations.py --split train --count 8
```

Explain YOLO label format:

```text
class_id x_center y_center width height
```

All coordinates are normalized between 0 and 1.

Open `configs/towncentre.yaml` and explain dataset registration:

- `path`
- `train`
- `val`
- `test`
- `names`

### 1:00-1:25 - Model Zoo Selection

Recommended classroom model:

- `yolo11n.pt`: fastest, best for CPU/Mac MPS demos.
- `yolo11s.pt`: better accuracy if a Windows learner has NVIDIA GPU.

Explain transfer learning:

- COCO-pretrained YOLO already knows "person".
- Fine-tuning adapts it to this CCTV camera angle and scale.
- In a 3-hour class, short training is enough to demonstrate workflow, not to claim production performance.

### 1:25-1:55 - Training, Stop, Resume

Mac M3 Pro:

```bash
python scripts/04_train_yolo.py --model yolo11n.pt --epochs 20 --imgsz 640 --batch 2 --device mps
```

Windows CPU:

```powershell
python scripts\04_train_yolo.py --model yolo11n.pt --epochs 10 --imgsz 640 --batch 2 --device cpu
```

Windows NVIDIA GPU:

```powershell
python scripts\04_train_yolo.py --model yolo11s.pt --epochs 30 --imgsz 960 --batch 8 --device 0
```

To demonstrate stop/resume, interrupt training with `Ctrl+C`, then run:

```bash
python scripts/05_resume_training.py
```

### 1:55-2:15 - Evaluation and Inference

Run:

```bash
python scripts/06_evaluate_and_infer.py
```

Explain metrics:

- Precision: when model predicts person, how often is it correct?
- Recall: how many real persons did it find?
- mAP50: quality at easier IoU threshold.
- mAP50-95: stricter metric across thresholds.

### 2:15-2:35 - Kalman Filter

Run:

```bash
python scripts/07_kalman_filter_demo.py
```

Explain:

- Measurement: observed detection center.
- Prediction: where the object should be based on velocity.
- Correction: prediction adjusted using measurement.

Key phrase: the Kalman filter gives tracking memory between frames.

### 2:35-2:55 - YOLO + Deep SORT

Run:

```bash
python scripts/08_track_yolo_deepsort.py --max-frames 450 --device cpu
```

Explain Deep SORT stages:

- YOLO produces detections.
- Kalman filter predicts existing track positions.
- Association matches new detections to old tracks.
- Appearance embedding helps preserve identity across occlusion.
- Track lifecycle handles new, confirmed, and deleted tracks.

Also show Ultralytics tracker comparison:

```bash
python scripts/09_track_ultralytics.py --tracker bytetrack.yaml
python scripts/09_track_ultralytics.py --tracker botsort.yaml
```

### 2:55-3:00 - Wrap

Finish with the full pipeline:

```text
Video + annotations
  -> preprocessing
  -> YOLO dataset
  -> pretrained model
  -> custom training
  -> evaluation
  -> inference detections
  -> tracking association
  -> tracked video with IDs
```

## Common Classroom Issues

- Dataset download fails: use Kaggle or Academic Torrents manually and place files under `data/raw/OxfordTownCentre`.
- MPS crash or out-of-memory on Mac: use `--imgsz 640 --batch 2 --device mps`. The training script disables mosaic and AMP automatically for MPS. If it still fails, use `--device cpu`.
- Windows CUDA not detected: install NVIDIA driver, restart terminal, then verify with `python -c "import torch; print(torch.cuda.is_available())"`.
- Deep SORT is slow: use shorter clips, lower confidence threshold carefully, or use Ultralytics ByteTrack for live demos.
