
from pathlib import Path
import sys
import pickle
import traceback

import streamlit as st
import numpy as np
import joblib
import torch
import torch.nn as nn

from PIL import Image
from torchvision import transforms, models


# =============== PAGE CONFIG ===============

st.set_page_config(
    page_title="DiabeticRetina AI",
    page_icon="👁️",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
PCA_PATH = BASE_DIR / "pca.pkl"


# =============== APP HEADER ===============

st.title("👁️ DiabeticRetina AI")
st.subheader("Diabetic Retinopathy Classification")


# =============== SYSTEM DIAGNOSTICS ===============

st.header("System Status")
st.write("Checking model files...")

st.write("Python version:", sys.version)
st.write("Joblib version:", joblib.__version__)
st.write("NumPy version:", np.__version__)
st.write("PyTorch version:", torch.__version__)

st.write("App directory:", str(BASE_DIR))

st.write("Repository files:")

try:
    files = sorted(
        [p.name for p in BASE_DIR.iterdir()]
    )
    st.write(files)
except Exception as e:
    st.error(f"Could not list files: {e}")

if MODEL_PATH.exists():
    st.success("model.pkl: Found")
    st.write(
        "Model file size:",
        MODEL_PATH.stat().st_size,
        "bytes"
    )

    try:
        with open(MODEL_PATH, "rb") as f:
            first_bytes = f.read(32)

        st.write(
            "Model first 32 bytes:",
            repr(first_bytes)
        )

    except Exception as e:
        st.error(f"Could not inspect model file: {e}")

else:
    st.error("model.pkl: Missing")


if PCA_PATH.exists():
    st.success("pca.pkl: Found")
    st.write(
        "PCA file size:",
        PCA_PATH.stat().st_size,
        "bytes"
    )
else:
    st.error("pca.pkl: Missing")

st.divider()


# =============== MODEL LOADING ===============

@st.cache_resource
def load_models():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not PCA_PATH.exists():
        raise FileNotFoundError(
            f"PCA file not found: {PCA_PATH}"
        )

    # Load PCA
    pca = joblib.load(PCA_PATH)

    # Load Random Forest model
    rf_model = joblib.load(MODEL_PATH)

    # Load ResNet18 feature extractor
    resnet = models.resnet18(
        weights=models.ResNet18_Weights.IMAGENET1K_V1
    )

    resnet.fc = nn.Identity()
    resnet.eval()

    return pca, rf_model, resnet


try:

    pca, rf_model, resnet = load_models()

    st.success("AI Model Loaded Successfully!")

    st.write("PCA components:", pca.n_components_)
    st.write(
        "Model type:",
        type(rf_model).__name__
    )

except Exception as e:

    st.error("Model loading failed!")

    st.code(
        f"{type(e).__name__}: {str(e)}"
    )

    st.subheader("Detailed Error")
    st.code(traceback.format_exc())

    st.warning(
        "Please share the complete System Status "
        "and Detailed Error output."
    )

    st.stop()


# =============== IMAGE TRANSFORMATION ===============

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# =============== CLASS LABELS ===============

class_names = {
    0: "No Diabetic Retinopathy",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative Diabetic Retinopathy"
}


# =============== IMAGE UPLOAD ===============

st.header("Upload Retinal Image")

uploaded_file = st.file_uploader(
    "Choose a retinal fundus image",
    type=["jpg", "jpeg", "png"]
)


# =============== PREDICTION ===============

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Retinal Image",
        use_container_width=True
    )

    if st.button("Predict Diabetic Retinopathy"):

        try:

            input_tensor = transform(
                image
            ).unsqueeze(0)

            with torch.no_grad():
                features = resnet(input_tensor)

            features = features.numpy()

            pca_features = pca.transform(features)

            prediction = rf_model.predict(
                pca_features
            )[0]

            st.subheader("Prediction Result")

            st.success(
                class_names.get(
                    int(prediction),
                    f"Unknown class: {prediction}"
                )
            )

            if hasattr(rf_model, "predict_proba"):

                probabilities = rf_model.predict_proba(
                    pca_features
                )[0]

                st.subheader("Prediction Probabilities")

                for i, probability in enumerate(probabilities):

                    class_id = int(rf_model.classes_[i])

                    label = class_names.get(
                        class_id,
                        f"Class {class_id}"
                    )

                    st.write(
                        f"{label}: {probability * 100:.2f}%"
                    )

                    st.progress(float(probability))

        except Exception as e:

            st.error("Prediction failed!")
            st.code(traceback.format_exc())


# =============== DISCLAIMER ===============

st.divider()

st.warning(
    "Disclaimer: This application is for educational "
    "and research purposes only. It is not a substitute "
    "for professional medical diagnosis."
)
