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
  2. Column segmentation (YOLO11-seg)
  3. Tilt measurement from each column mask
  4. Crack / damage segmentation inside each column
  5. Change detection between two visits (planned: ChangeFormer)
  6. Rule engine → progress % per area
        ↓
Web dashboard: progress, defects, reports per visit
```

## AI results so far

All models are trained with Ultralytics YOLO11 on public datasets, then tested on our own site photos.

| Model | Task | Classes | Result |
|---|---|---|---|
| Column segmentation | Instance segmentation | Complete column, Under-construction column | Mask mAP50 **0.93** (validation), **0.81** (test) |
| Concrete damage | Instance segmentation | 15 damage types (cracks and other defects) | Mask mAP50 **≈ 0.86** |

### How the column model got there

| Version | Data | Result | What we learned |
|---|---|---|---|
| v1: YOLO11s detection | Mendeley *Concrete Column Images* (501 images, mostly building façades from far away) | mAP50 0.991, mAP50-95 0.807 on its own validation set | Near-perfect score, but poor on our close-up site photos: the dataset did not look like real sites |
| v2: fine-tuned, 3 classes | v1 data + Roboflow *Elements_dataset_2025* (concrete / formwork / rebar columns) | mAP50 0.899 overall, 0.862 on the new data | Better, but still weak indoors, where columns sit inside brick walls and the 360° lens distorts them |
| v3: segmentation, 2 classes | Several column datasets merged, trained locally on an RTX 4050 | Mask mAP50 0.93 val, 0.81 test | Masks give the column outline, which the tilt measurement needs |

The main lesson: a high score on a public dataset says little until the model is tested on photos from the target sites.

### Tilt and crack pipeline

`smart_vision_pipeline.py` runs the whole analysis on one image:

1. Segments every column.
2. Fits the main axis of each column mask and measures its angle from vertical (tilt).
3. Runs the damage model and keeps only the defects that fall inside each column.
4. Writes one JSON/CSV row per column: ID, class, tilt angle, number and type of defects.

The tilt math has been checked on synthetic columns with known angles. Running the full pipeline on real 360° site photos is the next step.

## Model weights

`weights/best.pt` is the **column segmentation model** (v3 above): YOLO11s-seg, 2 classes (Complete Column, Under Construction Column), trained for 125 epochs at 640×640.

```bash
pip install ultralytics
```

```python
from ultralytics import YOLO

model = YOLO("weights/best.pt")
results = model.predict("site_photo.jpg", conf=0.25, save=True)  # saves the image with column masks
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

Python · Ultralytics YOLO11 (detection & segmentation) · PyTorch · OpenCV · Roboflow · Flutter · 360° camera

Code, notebooks and sample results will be added to this repository as each part is finished.
