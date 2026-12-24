"""Web demo of the Smart Vision 360 column segmentation model.

Run from the repository root:  streamlit run demo/app.py
"""
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from pi_heif import register_heif_opener
from ultralytics import YOLO

register_heif_opener()

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "column-segmentation-model" / "weights" / "best.pt"
EXAMPLES = Path(__file__).resolve().parent / "examples"
REPO = "https://github.com/joseph-emadd/Smart-Vision_360"
MAX_SIDE = 1600
COLORS = {0: (46, 160, 67), 1: (240, 136, 30)}  # RGB per class


@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    return YOLO(str(WEIGHTS))


def open_image(source):
    image = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    return image


def find_columns(image, conf):
    """Returns the annotated image and one row per column, left to right."""
    model = load_model()
    result = model.predict(image, imgsz=1024, conf=conf, retina_masks=True, verbose=False)[0]
    out = np.array(image)
    rows = []
    if result.masks is None:
        return out, rows

    order = result.boxes.xyxy[:, 0].argsort().tolist()
    fill = out.copy()
    polygons = [p.astype(np.int32) for p in result.masks.xy]
    for i in order:
        cv2.fillPoly(fill, [polygons[i]], COLORS[int(result.boxes.cls[i])])
    out = cv2.addWeighted(fill, 0.4, out, 0.6, 0)

    size = max(out.shape[:2]) / 1600
    thick = max(2, round(4 * size))
    for number, i in enumerate(order, 1):
        cls = int(result.boxes.cls[i])
        cv2.polylines(out, [polygons[i]], True, COLORS[cls], thick, cv2.LINE_AA)
        x1, y1, x2, y2 = result.boxes.xyxy[i].tolist()
        text = str(number)
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * size, thick)
        x, y = int((x1 + x2 - w) / 2), int((y1 + y2 + h) / 2)
        cv2.rectangle(out, (x - 6, y - h - 6), (x + w + 6, y + 8), (255, 255, 255), -1)
        cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1 * size, (20, 20, 20), thick, cv2.LINE_AA)
        rows.append({"Column": number, "Class": result.names[cls], "Confidence": round(float(result.boxes.conf[i]), 2)})
    return out, rows


st.set_page_config(page_title="Smart Vision 360: column segmentation", layout="wide")
st.title("Smart Vision 360: concrete column segmentation")
st.write(
    "Upload a construction-site photo and the model outlines every concrete column it finds. "
    f"It is part of a graduation project on construction site monitoring. [Code and results on GitHub]({REPO})"
)

examples = sorted(EXAMPLES.glob("*.jpg"))
left, right = st.columns([1, 2], gap="large")
with left:
    choice = st.radio("Example photo", examples, format_func=lambda p: p.stem[2:].replace("_", " ").capitalize())
    upload = st.file_uploader("Or upload your own", type=["jpg", "jpeg", "png", "heic"])
    conf = st.slider("Minimum confidence", 0.10, 0.90, 0.40, 0.05)
    st.caption("Uploaded photos are processed in memory and are not saved by this app.")

with right:
    try:
        photo = open_image(upload or choice)
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("This file could not be read as an image. Try a JPG or PNG photo.")
        st.stop()
    with st.spinner("Looking for columns..."):
        annotated, rows = find_columns(photo, conf)
    if rows:
        st.subheader(f"{len(rows)} column{'s' if len(rows) != 1 else ''} found")
    else:
        st.subheader("No columns found")
        st.write("Try a lower minimum confidence, or a photo where the columns are closer.")
    shown, original = st.tabs(["Result", "Original"])
    width = min(900, round(800 * photo.width / photo.height))  # keep tall photos on one screen
    shown.image(annotated, width=width)
    original.image(photo, width=width)
    if rows:
        st.write("Green: complete column. Orange: column under construction.")
        st.dataframe(rows, hide_index=True)

st.divider()
st.caption(
    "Model: YOLO26m-seg, mask mAP50 0.82 on 74 test photos of scenes kept out of training. "
    "It was trained on photos of two sites, so expect more mistakes on very different buildings."
)
