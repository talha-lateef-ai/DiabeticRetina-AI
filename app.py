
import os
from pathlib import Path

import streamlit as st
import numpy as np
import joblib
import torch
import torch.nn as nn

from PIL import Image, ImageFile
from torchvision import transforms, models

# --------------------------------
# 1. APP CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="DiabeticRetina AI",
    page_icon="👁️",
    layout="centered"
)

ImageFile.LOAD_TRUNCATED_IMAGES = True

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model.pkl"
PCA_PATH = BASE_DIR / "pca.pkl"

LABELS = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR"
}

# --------------------------------
# 2. APP INTERFACE
# --------------------------------

st.title("👁️ DiabeticRetina AI")

st.subheader("Diabetic Retinopathy Classification")

st.write(
    "Upload a retinal fundus image to get "
    "a predicted diabetic retinopathy grade."
)

st.divider()

# --------------------------------
# 3. CHECK MODEL FILES
# --------------------------------

st.sidebar.header("System Status")

st.sidebar.write("Checking model files...")

if MODEL_PATH.exists():
    st.sidebar.success("model.pkl found")
else:
    st.sidebar.error("model.pkl missing")

if PCA_PATH.exists():
    st.sidebar.success("pca.pkl found")
else:
    st.sidebar.error("pca.pkl missing")

# --------------------------------
# 4. LOAD TRAINED MODELS
# --------------------------------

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

    # Load pretrained ResNet18
    resnet = models.resnet18(
        weights=models.ResNet18_Weights.IMAGENET1K_V1
    )

    resnet.fc = nn.Identity()
    resnet.eval()

    return pca, rf_model, resnet


try:

    with st.spinner("Loading AI model..."):

        pca, rf_model, resnet = load_models()

    st.success("AI model loaded successfully!")

except Exception as e:

    st.error("Model loading failed!")

    st.exception(e)

    st.info(
        "Check whether model.pkl and pca.pkl "
        "are present in the repository root."
    )

    st.stop()

# --------------------------------
# 5. IMAGE PREPROCESSING
# --------------------------------

transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )

])

# --------------------------------
# 6. IMAGE UPLOAD
# --------------------------------

uploaded_file = st.file_uploader(
    "Choose a retinal fundus image",
    type=["jpg", "jpeg", "png"]
)

# --------------------------------
# 7. IMAGE DISPLAY AND PREDICTION
# --------------------------------

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Retinal Image",
            use_container_width=True
        )

        if st.button(
            "Analyze Image",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Analyzing retinal image..."):

                # Convert image into tensor
                image_tensor = transform(image).unsqueeze(0)

                # Extract ResNet18 features
                with torch.no_grad():

                    features = resnet(image_tensor)

                    features = features.cpu().numpy()

                # Apply PCA transformation
                reduced_features = pca.transform(features)

                # Check feature dimensions
                if reduced_features.shape[1] != 100:
                    raise ValueError(
                        "Unexpected PCA feature dimensions."
                    )

                # Random Forest prediction
                prediction = int(
                    rf_model.predict(reduced_features)[0]
                )

                if prediction not in LABELS:
                    raise ValueError(
                        f"Unknown predicted class: {prediction}"
                    )

                # Display result
                st.divider()

                st.subheader("Prediction Result")

                st.success(
                    f"Predicted DR Grade: {prediction}"
                )

                st.title(LABELS[prediction])

                # Display class probabilities
                if hasattr(rf_model, "predict_proba"):

                    probabilities = rf_model.predict_proba(
                        reduced_features
                    )[0]

                    st.subheader("Class Probabilities")

                    for class_id, probability in zip(
                        rf_model.classes_,
                        probabilities
                    ):

                        class_name = LABELS[int(class_id)]

                        st.write(
                            f"{class_name}: "
                            f"{probability * 100:.2f}%"
                        )

                        st.progress(
                            float(probability)
                        )

    except Exception as e:

        st.error("Image prediction failed.")

        st.exception(e)

# --------------------------------
# 8. MEDICAL DISCLAIMER
# --------------------------------

st.divider()

st.warning(
    "Medical Disclaimer: This AI project is for "
    "educational and research purposes only. "
    "It is not a medical diagnosis or a replacement "
    "for professional eye examination."
)

st.caption("DiabeticRetina AI | Machine Learning Project")
