# 🏗️ Smart Vision 360

**AI construction-site monitoring from 360° photos.** Graduation project, B.Sc. Computer Science, Modern Academy Cairo. *In progress.*

**[Try the column model in your browser](https://smart-vision-360.streamlit.app/)**: upload a site photo and see the columns it finds. The free server sleeps when unused, so the first load can take a while.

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
  4. Crack segmentation inside each column
  5. Change detection between two visits (planned: ChangeFormer)
  6. Rule engine → progress % per area
        ↓
Web dashboard: progress, defects, reports per visit
```

## AI results so far

The models are trained with Ultralytics YOLO. The current column model (v4, YOLO26m-seg) is trained on photos of two construction sites; the crack model is YOLO11, and a new version is being trained.

| Model | Task | Classes | Result |
|---|---|---|---|
| [Column segmentation](column-segmentation-model/) | Instance segmentation | Complete column, Under-construction column | v4: mask mAP50 **0.91** (validation), **0.82** (test) |
| Crack segmentation | Instance segmentation | Crack | In progress: a new version is being trained, results will be added when it is tested |

![Columns detected in a site photo](column-segmentation-model/results/sample_prediction.jpg)

*Hand-picked example from the column model. Full results, limits and usage: [column-segmentation-model](column-segmentation-model/).*

### Tilt and crack pipeline

[`smart_vision_pipeline.py`](inspection-pipeline/) runs the whole analysis on a 360° photo:

1. Splits the panorama into 6 views and segments every column, counting each one once.
2. Measures the tilt of each column in 3D and corrects for the tilt of the camera.
3. Looks for cracks inside the close columns, at full resolution.
4. Saves annotated images, a JSON file and a CSV with one row per column.

The tilt math has been checked on synthetic columns with known angles, and the pipeline has been run on 164 real 360° photos. The tilt and crack results have not been compared with on-site measurements yet.

## Repository structure

```text
Smart-Vision_360/
├── README.md
├── column-segmentation-model/
│   ├── README.md      results, limits and how to use the model
│   ├── weights/       trained model (best.pt)
│   ├── training/      notebooks and the data split
│   └── results/       curves, confusion matrix, sample prediction
├── inspection-pipeline/
│   ├── README.md      how to run it and what it outputs
│   └── smart_vision_pipeline.py
├── demo/              web demo (Streamlit)
└── packages.txt       system packages for the demo server
```

## Status

- [x] Idea, architecture and first defense
- [x] Column segmentation model
- [x] Web demo of the column model
- [ ] Crack segmentation model (new version in training)
- [x] Tilt and crack analysis script
- [x] Run the pipeline on real 360° site photos
- [ ] Compare tilt and crack results with on-site measurements
- [ ] Change detection between visits
- [ ] Area / progress measurement (scope being agreed with the supervisor)
- [ ] Integration with the backend, Flutter app and web dashboard

## Team

| Member | Role |
|---|---|
| **Joseph Emad** | Team leader, AI (column and crack models, tilt and crack pipeline) |
| Salma Mohamed | AI (crack detection) |
| Karmina Ayman | Backend |
| Salwa Hesham | Frontend / web dashboard |
| Seif Mahmoud | Flutter mobile app |

Supervised by **Dr. Mona**, Modern Academy Cairo.

## Tech

Python · Ultralytics YOLO26 / YOLO11 (detection & segmentation) · PyTorch · OpenCV · Roboflow · Flutter · 360° camera

Code, notebooks and sample results will be added to this repository as each part is finished.
