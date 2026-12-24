# 🏗️ Smart Vision 360

**AI construction-site monitoring from 360° photos.** Graduation project, B.Sc. Computer Science, Modern Academy Cairo. *In progress.*

A site engineer walks the site with a 360° camera. The system stores each visit, finds structural elements such as concrete columns, checks them for tilt and cracks, compares visits over time, and shows progress and issues on a web dashboard.

## Why

Tools like Buildots and OpenSpace need a full BIM model of the building, which many construction sites do not have. Smart Vision 360 is designed to work from the **site plan only**, plus the photos the team already takes.

## How it works

```text
360° camera + mobile app (site visit)
        ↓
Backend: stores visits, photos and the project plan
        ↓
AI pipeline
  1. Pre-processing (OpenCV)
  2. Column segmentation (YOLO26-seg)
  3. Tilt measurement from each column mask
  4. Crack / damage segmentation inside each column
  5. Change detection between two visits (planned: ChangeFormer)
  6. Rule engine → progress % per area
        ↓
Web dashboard: progress, defects, reports per visit
```

## AI results so far

The models are trained with Ultralytics YOLO. The current column model (v4, YOLO26m-seg) is trained on photos of two construction sites; the concrete damage model is YOLO11 trained on public data.

| Model | Task | Classes | Result |
|---|---|---|---|
| Column segmentation | Instance segmentation | Complete column, Under-construction column | v4: mask mAP50 **0.91** (validation), **0.82** (test) |
| Concrete damage | Instance segmentation | 15 damage types (cracks and other defects) | Mask mAP50 **≈ 0.86** |

### How the column model got there

| Version | Data | Result | What we learned |
|---|---|---|---|
| v1: YOLO11s detection | Mendeley *Concrete Column Images* (501 images, mostly building façades from far away) | mAP50 0.991, mAP50-95 0.807 on its own validation set | Near-perfect score, but poor on our close-up site photos: the dataset did not look like real sites |
| v2: fine-tuned, 3 classes | v1 data + Roboflow *Elements_dataset_2025* (concrete / formwork / rebar columns) | mAP50 0.899 overall, 0.862 on the new data | Better, but still weak indoors, where columns sit inside brick walls and the 360° lens distorts them |
| v3: segmentation, 2 classes | Several column datasets merged, trained locally on an RTX 4050 | Mask mAP50 0.93 val, 0.81 test | Masks give the column outline, which the tilt measurement needs |
| **v4 (current)**: YOLO26m-seg at 1024 px, 2 classes | 499 photos of two construction sites, split by scene | Mask mAP50 0.91 val, 0.82 test (mAP50-95: 0.71 val, 0.59 test) | Photos of the same spot never cross splits, so the test score is not inflated by near-duplicates |

v3 and v4 were scored on different test sets, so their numbers are not directly comparable.

The main lesson: a high score on a public dataset says little until the model is tested on photos from the target sites.

### Tilt and crack pipeline

`smart_vision_pipeline.py` runs the whole analysis on one image:

1. Segments every column.
2. Fits the main axis of each column mask and measures its angle from vertical (tilt).
3. Runs the damage model and keeps only the defects that fall inside each column.
4. Writes one JSON/CSV row per column: ID, class, tilt angle, number and type of defects.

The tilt math has been checked on synthetic columns with known angles. Running the full pipeline on real 360° site photos is the next step.

## Column model v4

Test set: 74 photos, 282 columns, no scene shared with training.

| Class | Test columns | Box mAP50 | Mask mAP50 | Mask mAP50-95 |
|---|---|---|---|---|
| Complete Column | 277 | 0.926 | 0.920 | 0.717 |
| Under Construction Column | 5 | 0.820 | 0.719 | 0.454 |
| **Mean** | 282 | **0.873** | **0.820** | **0.586** |

![Column segmentation on a site photo](column_model/results/sample_prediction.jpg)

*Hand-picked example: 14 columns detected in one site photo, near and far (cropped).*

**Limits**

- Under Construction has only 5 columns in the test set and 5 in validation, so its score is very unstable. More labelled examples are needed.
- Both sites also appear in training. The score does not measure performance on a completely new site.

**Training:** 349 training photos (photos with Under Construction columns repeated 3 times), 1024 px, batch 2, AdamW, stopped early after 135 epochs on an RTX 4050 Laptop GPU.

**360° video:** `test_360_video.ipynb` turns each 360° frame into 6 normal views and runs the model on each one. It was run on 30 frames of a site video. That video has no labels, so there is no accuracy figure for it.

| File | Content |
|---|---|
| `column_model/column_segmentation_training.ipynb` | Training, evaluation and label audit |
| `column_model/make_split.py` | Finds photos of the same spot (SIFT matching) and keeps them in one split |
| `column_model/split_manifest.csv` | The exact split used |
| `column_model/test_360_video.ipynb` | Test on 360° video |
| `column_model/results/` | Curves, confusion matrix, training log and settings |

Dataset: [column-segmentation v5 on Roboflow](https://universe.roboflow.com/salma-halim/column-segmentation-7schs/dataset/5) (CC BY 4.0). The photos are not stored here, and image outputs were removed from the notebooks because some show people.

## Model weights

| File | Model |
|---|---|
| `weights/best.pt` | **v4 (current)**: YOLO26m-seg, use `imgsz=1024` |
| `weights/v3_yolo11s/` | v3: YOLO11s-seg, 125 epochs at 640×640 |

Classes: `Complete Column`, `Under Construction Column`.

```bash
pip install -U ultralytics
```

```python
from ultralytics import YOLO

model = YOLO("weights/best.pt")
results = model.predict("site_photo.jpg", imgsz=1024, conf=0.4, retina_masks=True, save=True)
```

## Status

- [x] Idea, architecture and first defense
- [x] Column segmentation model
- [x] Concrete damage segmentation model
- [x] Tilt and crack analysis script
- [ ] Run the pipeline on real 360° site visits
- [ ] Change detection between visits
- [ ] Area / progress measurement (scope being agreed with the supervisor)
- [ ] Integration with the backend, Flutter app and web dashboard

## Team

| Member | Role |
|---|---|
| **Joseph Emad** | Team leader, AI (column and concrete damage models, tilt and crack pipeline) |
| Salma Mohamed | AI (crack detection) |
| Karmina Ayman | Backend |
| Salwa Hesham | Frontend / web dashboard |
| Seif Mahmoud | Flutter mobile app |

Supervised by **Dr. Mona**, Modern Academy Cairo.

## Tech

Python · Ultralytics YOLO26 / YOLO11 (detection & segmentation) · PyTorch · OpenCV · Roboflow · Flutter · 360° camera

Code, notebooks and sample results will be added to this repository as each part is finished.
