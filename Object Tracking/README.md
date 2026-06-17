# Object Tracking 3-Hour Hands-On Class

This repository is a complete instructor-ready class pack for object detection and tracking using a real dataset, not dummy data.

Dataset: Oxford Town Centre pedestrian tracking dataset  
Model: Ultralytics YOLO fine-tuned for `person` detection  
Tracking: Kalman filter, YOLO + Deep SORT, and Ultralytics ByteTrack/BoT-SORT comparison

## What You Will Teach

1. Object tracking concepts
2. Selecting a real custom dataset
3. Annotation and label format conversion
4. Registering a dataset for YOLO training
5. Choosing a pretrained model from the model zoo
6. Training, stopping, and resuming training
7. Evaluating the detector
8. Running inference locally and in Colab
9. Kalman filter fundamentals
10. YOLO for detection
11. Deep SORT for identity tracking
12. Combining detection and tracking into one pipeline

## Folder Structure

```text
.
├── configs/
│   └── towncentre.yaml
├── data/
│   ├── raw/
│   └── processed/
├── notes/
│   ├── INSTRUCTOR_NOTES.md
│   ├── DATASET_AND_ETHICS.md
│   └── COLAB_INFERENCE.md
├── scripts/
│   ├── 01_download_data.py
│   ├── 02_prepare_yolo_dataset.py
│   ├── 03_preview_annotations.py
│   ├── 04_train_yolo.py
│   ├── 05_resume_training.py
│   ├── 06_evaluate_and_infer.py
│   ├── 07_kalman_filter_demo.py
│   ├── 08_track_yolo_deepsort.py
│   └── 09_track_ultralytics.py
└── outputs/
```

## Dataset

Use Oxford Town Centre. It contains a real street video and person annotations in `.top` format.

References:

- Academic Torrents: https://academictorrents.com/details/35e83806d9362a57be736f370c821960eb2f2a01
- Papers With Code: https://paperswithcode.com/dataset/oxford-town-center
- Ultralytics docs: https://docs.ultralytics.com/

Important: this dataset has privacy and consent concerns because it uses public CCTV footage. Use it only for education/research and discuss the ethics note in `notes/DATASET_AND_ETHICS.md`.

## Setup on MacBook M3 Pro

Open Terminal in this folder.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-mac-m3.txt
```

Verify Apple Silicon acceleration:

```bash
python -c "import torch; print('MPS:', torch.backends.mps.is_available())"
```

If MPS is not available, use `--device cpu` in training commands.

## Setup on Windows

Open PowerShell in this folder.

CPU or unknown GPU:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-windows.txt
```

NVIDIA CUDA machine:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-windows-cuda.txt
```

Verify CUDA if the machine has an NVIDIA GPU:

```powershell
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

If CUDA is not available, use `--device cpu`.

## Step 1: Download the Dataset

```bash
python scripts/01_download_data.py
```

Windows:

```powershell
python scripts\01_download_data.py
```

If automatic download fails, manually download from Academic Torrents or Kaggle and place these files here:

```text
data/raw/OxfordTownCentre/TownCentreXVID.mp4
data/raw/OxfordTownCentre/TownCentre-groundtruth.top
data/raw/OxfordTownCentre/TownCentre-calibration.ci
```

An `.avi` video is also accepted.

## Step 2: Convert Annotations to YOLO Format

```bash
python scripts/02_prepare_yolo_dataset.py --frame-step 5 --max-frame 3000
```

This creates:

```text
data/processed/towncentre_yolo/images/train
data/processed/towncentre_yolo/images/val
data/processed/towncentre_yolo/images/test
data/processed/towncentre_yolo/labels/train
data/processed/towncentre_yolo/labels/val
data/processed/towncentre_yolo/labels/test
```

Preview labels:

```bash
python scripts/03_preview_annotations.py --split train --count 8
```

Outputs go to:

```text
outputs/annotation_previews
```

## Step 3: Register the Dataset

Open:

```text
configs/towncentre.yaml
```

It tells YOLO where the dataset lives and what class names exist.

## Step 4: Select a Pretrained Model

Recommended:

- `yolo11n.pt`: fastest, best for live teaching.
- `yolo11s.pt`: better quality if Windows learners have NVIDIA GPUs.

The model file downloads automatically the first time Ultralytics runs.

## Step 5: Train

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

Best weights:

```text
runs/detect/towncentre_yolo11/weights/best.pt
```

## Step 6: Stop or Resume Training

To demonstrate stopping, press `Ctrl+C` while training.

Resume:

```bash
python scripts/05_resume_training.py
```

Windows:

```powershell
python scripts\05_resume_training.py
```

## Step 7: Evaluate and Run Inference

```bash
python scripts/06_evaluate_and_infer.py
```

Outputs:

```text
runs/val/towncentre_eval
runs/predict/towncentre_video
```

## Step 8: Kalman Filter Demo

```bash
python scripts/07_kalman_filter_demo.py
```

Output:

```text
outputs/kalman_filter_demo.mp4
```

Use this to explain prediction, measurement, and correction.

## Step 9: YOLO + Deep SORT

```bash
python scripts/08_track_yolo_deepsort.py --max-frames 450 --device cpu
```

Output:

```text
outputs/deepsort_tracking.mp4
```

## Step 10: Compare with ByteTrack or BoT-SORT

```bash
python scripts/09_track_ultralytics.py --tracker bytetrack.yaml
python scripts/09_track_ultralytics.py --tracker botsort.yaml
```

Outputs:

```text
runs/track/towncentre_bytetrack
runs/track/towncentre_botsort
```

## Suggested Class Timing

- 0:00-0:15: Tracking overview
- 0:15-0:35: Dataset and annotation format
- 0:35-1:00: Preprocessing and YOLO dataset registration
- 1:00-1:25: Model selection and transfer learning
- 1:25-1:55: Training, stopping, resuming
- 1:55-2:15: Evaluation and inference
- 2:15-2:35: Kalman filter
- 2:35-2:55: Deep SORT and tracker comparison
- 2:55-3:00: Wrap-up

Use `notes/INSTRUCTOR_NOTES.md` as the teaching script.

## Colab Inference

Use `notes/COLAB_INFERENCE.md` to run inference in Google Colab after uploading `best.pt` and the video.

## Troubleshooting

Mac M3 Pro:

- The training script automatically enables MPS-safe settings: smaller image size, smaller batch, no mosaic augmentation, and AMP disabled.
- If MPS still fails because of a local PyTorch build issue, use `--device cpu`.
- If memory is low, reduce `--imgsz 640` and `--batch 2`.

Windows:

- If CUDA is unavailable, verify NVIDIA driver installation and restart PowerShell.
- If installation fails, create a fresh virtual environment and run `pip install --upgrade pip`.

Dataset:

- If download fails, use Academic Torrents or Kaggle manually.
- Ensure filenames match the expected names.

## Instructor Shortcut Commands

Mac:

```bash
source .venv/bin/activate
python scripts/01_download_data.py
python scripts/02_prepare_yolo_dataset.py --frame-step 5 --max-frame 3000
python scripts/03_preview_annotations.py
python scripts/04_train_yolo.py --device mps --epochs 20 --imgsz 640 --batch 2
python scripts/06_evaluate_and_infer.py --device mps
python scripts/07_kalman_filter_demo.py
python scripts/08_track_yolo_deepsort.py --max-frames 450 --device cpu
```

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
python scripts\01_download_data.py
python scripts\02_prepare_yolo_dataset.py --frame-step 5 --max-frame 3000
python scripts\03_preview_annotations.py
python scripts\04_train_yolo.py --device cpu --epochs 10 --imgsz 640 --batch 2
python scripts\06_evaluate_and_infer.py --device cpu
python scripts\07_kalman_filter_demo.py
python scripts\08_track_yolo_deepsort.py --max-frames 450 --device cpu
```
