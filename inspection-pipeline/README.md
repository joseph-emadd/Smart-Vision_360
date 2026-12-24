# Inspection Pipeline

Takes 360° site photos and reports, for every concrete column, its class, its tilt and the cracks found on it. Part of [Smart Vision 360](../README.md).

## Run

```bash
pip install ultralytics opencv-python pillow pillow-heif
python smart_vision_pipeline.py --input photos --out results
```

The column model is loaded from [`column-segmentation-model/weights/best.pt`](../column-segmentation-model/). To include the crack step, pass a crack segmentation model (it is not in this repository yet):

```bash
python smart_vision_pipeline.py --input photos --out results --crack-model path/to/crack_model.pt
```

## Steps

1. A 2:1 image is treated as a 360° panorama and split into 6 overlapping views. Other images are treated as normal photos.
2. The column model segments the columns in each view. Overlapping detections are counted once.
3. A person model removes detections that are really people and flags columns with someone in front of them.
4. The centerline of each column gives its tilt in 3D. Camera tilt is estimated from all columns and removed.
5. Close columns are cut into 640 px tiles at full resolution and checked for cracks.

## Output

| File | Content |
|---|---|
| `*_pred.jpg` | Each view with the columns, tilt and cracks drawn on it |
| `summary.csv` | One row per column |
| `results.json` | Full details per photo |
| `cracks/` | Close-ups of the columns with cracks |

## Limits

- Camera tilt correction assumes the columns are vertical on average. If the whole building leans the same way, that lean is hidden.
- Tilt is only reported for complete columns that are close, uncovered and fully visible. The others are marked as not reliable, with the reason.
- For normal (not 360°) photos only the raw tilt is given, because the camera tilt is unknown.
- Tilt and crack results have not been compared with on-site measurements yet.
