
import os
from pathlib import Path

import streamlit as st
import numpy as np
import joblib
import torch
import torch.nn as nn

from PIL import Image
from torchvision import transforms, models


# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="DiabeticRetina AI",
    page_icon="👁️",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model.pkl"
PCA_PATH = BASE_DIR / "pca.pkl"


# ---------------- SYSTEM STATUS ----------------

st.title("👁️ DiabeticRetina AI")
st.subheader("Diabetic Retinopathy Classification")

st.write("## System Status")
st.write("Checking model files...")

st.write("App directory:", str(BASE_DIR))

st.write(
    "Repository files:",
    [p.name for p in BASE_DIR.iterdir()]
)

st.write(
    "model.pkl:",
    "Found" if MODEL_PATH.exists() else "Missing"
)

st.write(
    "pca.pkl:",
    "Found" if PCA_PATH.exists() else "Missing"
)

st.divider()


# ---------------- MODEL LOADING ----------------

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

    pca = joblib.load(PCA_PATH)
    rf_model = joblib.load(MODEL_PATH)

    resnet = models.resnet18(
        weights=models.ResNet18_Weights.IMAGENET1K_V1
    )

    resnet.fc = nn.Identity()
    resnet.eval()

    return pca, rf_model, resnet


try:
    pca, rf_model, resnet = load_models()

    st.success("AI Model Loaded Successfully!")

except Exception as e:
    st.error("Model loading failed!")
    st.exception(e)

    st.info(
        "Please check the Repository files list above. "
        "Ensure model.pkl and pca.pkl are in the repository root."
    )

    st.stop()


# ---------------- IMAGE PROCESSING ----------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


# ---------------- CLASS LABELS ----------------

class_names = {
    0: "No Diabetic Retinopathy",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative Diabetic Retinopathy"
}


# ---------------- IMAGE UPLOAD ----------------

st.header("Upload Retinal Image")

uploaded_file = st.file_uploader(
    "Choose a retinal fundus image",
    type=["jpg", "jpeg", "png"]
)


# ---------------- PREDICTION ----------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Retinal Image",
        use_container_width=True
    )

    if st.button("Predict Diabetic Retinopathy"):

        try:
            input_tensor = transform(image).unsqueeze(0)

            with torch.no_grad():
                features = resnet(input_tensor)

            features = features.numpy()

            pca_features = pca.transform(features)

            prediction = rf_model.predict(pca_features)[0]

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

                for class_id, probability in enumerate(probabilities):

                    label = class_names.get(
                        int(rf_model.classes_[class_id]),
                        "Unknown"
                    )

                    st.write(
                        f"{label}: {probability * 100:.2f}%"
                    )

                    st.progress(float(probability))

        except Exception as e:
            st.error("Prediction failed!")
            st.exception(e)


# ---------------- DISCLAIMER ----------------

st.divider()

st.warning(
    "Disclaimer: This application is for educational "
    "and research purposes only. It is not a substitute "
    "for professional medical diagnosis."
)
