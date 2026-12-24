# Column Segmentation Model

Finds concrete columns in construction-site photos and outlines each one with a mask. Part of [Smart Vision 360](../README.md), which uses the masks to measure tilt and to look for cracks inside each column.

**Current version:** v4, YOLO26m-seg at 1024 px. **Classes:** `Complete Column`, `Under Construction Column`.

![Columns detected in a site photo](results/sample_prediction.jpg)

*Hand-picked example: 14 columns detected in one site photo, near and far (cropped).*

**[Try it in your browser](https://smart-vision-360.streamlit.app/)**

## Quick start

Run from this folder:

```bash
pip install -U ultralytics
```

```python
from ultralytics import YOLO

model = YOLO("weights/best.pt")
results = model.predict("site_photo.jpg", imgsz=1024, conf=0.4, retina_masks=True, save=True)
```

## Results

Test set: 74 photos, 282 columns, no scene shared with training.

| Class | Test columns | Box mAP50 | Mask mAP50 | Mask mAP50-95 |
|---|---|---|---|---|
| Complete Column | 277 | 0.926 | 0.920 | 0.717 |
| Under Construction Column | 5 | 0.820 | 0.719 | 0.454 |
| **Mean** | 282 | **0.873** | **0.820** | **0.586** |

| Precision-recall (mask, test set) | Confusion matrix (test set) |
|---|---|
| ![Mask PR curve](results/test_mask_PR_curve.png) | ![Confusion matrix](results/test_confusion_matrix.png) |

## Limits

- Under Construction has only 5 columns in the test set and 5 in validation, so its score is very unstable. More labelled examples are needed.
- Both sites also appear in training. The score does not measure performance on a completely new site.

## Training

349 training photos (photos with Under Construction columns repeated 3 times), 1024 px, batch 2, AdamW, stopped early after 135 epochs on an RTX 4050 Laptop GPU.

Photos of the same spot are found with SIFT matching and always kept in the same split, so near-duplicate photos cannot inflate the test score.

![Training curves](results/training_curves.png)

**360° video:** [`test_360_video.ipynb`](training/test_360_video.ipynb) turns each 360° frame into 6 normal views and runs the model on each one. It was run on 30 frames of a site video. That video has no labels, so there is no accuracy figure for it.

To retrain, download the dataset (YOLOv8 format), unzip it inside `training/`, and run the notebook from there. Update the paths in the notebooks to match your machine.

**Dataset:** [column-segmentation v5 on Roboflow](https://universe.roboflow.com/salma-halim/column-segmentation-7schs/dataset/5) (CC BY 4.0). The photos are not stored here, and image outputs were removed from the notebooks because some show people.

## Version history

Only the current model (v4) is stored in this repository.

| Version | Data | Result | What we learned |
|---|---|---|---|
| v1: YOLO11s detection | Mendeley *Concrete Column Images* (501 images, mostly building façades from far away) | mAP50 0.991, mAP50-95 0.807 on its own validation set | Near-perfect score, but poor on our close-up site photos: the dataset did not look like real sites |
| v2: fine-tuned, 3 classes | v1 data + Roboflow *Elements_dataset_2025* (concrete / formwork / rebar columns) | mAP50 0.899 overall, 0.862 on the new data | Better, but still weak indoors, where columns sit inside brick walls and the 360° lens distorts them |
| v3: segmentation, 2 classes | Several column datasets merged, trained locally on an RTX 4050 | Mask mAP50 0.93 val, 0.81 test | Masks give the column outline, which the tilt measurement needs |
| **v4 (current)**: YOLO26m-seg at 1024 px, 2 classes | 499 photos of two construction sites, split by scene | Mask mAP50 0.91 val, 0.82 test (mAP50-95: 0.71 val, 0.59 test) | Photos of the same spot never cross splits, so the test score is not inflated by near-duplicates |

v3 and v4 were scored on different test sets, so their numbers are not directly comparable.

The main lesson: a high score on a public dataset says little until the model is tested on photos from the target sites.

## Files

| Path | Content |
|---|---|
| `weights/best.pt` | The trained model (v4, YOLO26m-seg), use `imgsz=1024` |
| `training/column_segmentation_training.ipynb` | Training, evaluation and label audit |
| `training/make_split.py` | Scene-aware train / val / test split |
| `training/split_manifest.csv` | The exact split used |
| `training/test_360_video.ipynb` | Test on 360° video |
| `results/` | Curves, confusion matrix, training log and settings |
