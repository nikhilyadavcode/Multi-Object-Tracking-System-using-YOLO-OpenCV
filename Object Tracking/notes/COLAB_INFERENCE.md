# Colab Inference Guide

Use this section after training locally or after training in Colab.

## Option A: Upload Your Trained Weights

Upload:

```text
runs/detect/towncentre_yolo11/weights/best.pt
```

Then run:

```python
!pip install ultralytics opencv-python

from ultralytics import YOLO

model = YOLO("/content/best.pt")
model.predict(
    source="/content/TownCentreXVID.mp4",
    conf=0.30,
    save=True
)
```

## Option B: Track in Colab

```python
!pip install ultralytics

from ultralytics import YOLO

model = YOLO("/content/best.pt")
model.track(
    source="/content/TownCentreXVID.mp4",
    tracker="bytetrack.yaml",
    conf=0.30,
    save=True
)
```

The output usually appears under:

```text
/content/runs/detect/predict
/content/runs/track/predict
```

## Teaching Note

Use Colab mostly for inference if learners have weaker laptops. Full training is possible, but dataset upload/download time can interrupt a 3-hour class.
