"""Streamlit app for insect species classification.

One app serves both trained models:
  - Transfer learning (MobileNetV2, fine-tuned) -- the main model
  - CNN from scratch -- the baseline

Run locally:  streamlit run app.py
"""

import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

# =========================
# CONFIG
# =========================
ROOT = Path(__file__).parent
IMG_SIZE = (192, 192)  # must match the training resolution in the notebook

# Trained .keras files are too large for GitHub, so they are downloaded
# from Google Drive on first run and cached on disk.
MODELS = {
    "Transfer learning (MobileNetV2)": {
        "file_id": "1rEOLOTp6rChtflDyYA0OMtK8jweuEjS2",
        "path": ROOT / "models" / "transfer_model.keras",
        "caption": "Main model: ImageNet-pretrained MobileNetV2, fine-tuned on 16 species.",
    },
    "CNN from scratch (baseline)": {
        "file_id": "1n8rgaMnq5489tXRfh6Mn45nAa19SEPiL",
        "path": ROOT / "models" / "cnn_model.keras",
        "caption": "Baseline: a 3-block CNN trained without pretrained weights.",
    },
}

with open(ROOT / "class_names.json", encoding="utf-8") as f:
    CLASS_NAMES = json.load(f)


def pretty(name: str) -> str:
    """'Aedes_aegypti' -> 'Aedes aegypti'."""
    return name.replace("_", " ")


# =========================
# MODEL LOADING
# =========================
@st.cache_resource(show_spinner=False)
def load_model(model_name: str):
    import gdown
    import keras

    cfg = MODELS[model_name]
    path = Path(cfg["path"])
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with st.spinner("Downloading model (first run only)..."):
            try:
                gdown.download(id=cfg["file_id"], output=str(path), quiet=True)
            except Exception:
                path.unlink(missing_ok=True)
        if not path.exists() or path.stat().st_size < 100_000:
            path.unlink(missing_ok=True)
            st.error(
                "The model file could not be downloaded. Make sure it is shared on "
                "Google Drive as 'Anyone with the link'."
            )
            st.stop()
    return keras.models.load_model(path, compile=False)


def preprocess(image: Image.Image) -> np.ndarray:
    """Same preprocessing as training: RGB, 192x192 bilinear resize, scale to [0, 1]."""
    img = image.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


# =========================
# UI
# =========================
st.set_page_config(page_title="Insect Species Classifier", layout="centered")

st.title("Insect Species Classifier")
st.caption(
    "Identifies 16 species of mosquitoes, ticks, fleas, lice and bed bugs "
    "from a photo, using deep learning."
)

model_name = st.radio("Model", list(MODELS), horizontal=True)
st.caption(MODELS[model_name]["caption"])
st.divider()

uploaded_file = st.file_uploader("Upload an insect image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded image", width="stretch")

    model = load_model(model_name)

    with st.spinner("Classifying..."):
        preds = model.predict(preprocess(image), verbose=0)[0]

    top = np.argsort(preds)[::-1][:3]
    best, confidence = top[0], float(preds[top[0]])

    st.divider()
    st.success(f"Prediction: **{pretty(CLASS_NAMES[best])}**")
    st.progress(confidence, text=f"Confidence: {confidence:.0%}")

    st.subheader("Top 3 predictions")
    for i in top:
        st.write(f"{pretty(CLASS_NAMES[i])} — {preds[i]:.0%}")

    st.caption(
        "Research prototype: the model was evaluated at 72% accuracy on the "
        "validation set, so predictions can be wrong. Do not use it for medical "
        "or pest-control decisions."
    )
