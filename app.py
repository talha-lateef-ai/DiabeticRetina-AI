
import streamlit as st
import numpy as np
import joblib
import torch
import torch.nn as nn

from PIL import Image, ImageFile
from torchvision import transforms, models

ImageFile.LOAD_TRUNCATED_IMAGES = True

st.set_page_config(
    page_title="DiabeticRetina AI",
    page_icon="👁️",
    layout="centered"
)

st.title("👁️ DiabeticRetina AI")
st.write("Diabetic Retinopathy Classification")
st.write("Upload a retinal fundus image to get a predicted DR grade.")

LABELS = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR"
}

# Load saved models
@st.cache_resource
def load_models():
    pca = joblib.load("pca.pkl")
    rf_model = joblib.load("model.pkl")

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
    st.error(f"Model loading failed: {e}")
    st.stop()

# Same preprocessing used during training
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])

uploaded_file = st.file_uploader(
    "Upload retinal fundus image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Retinal Image",
        use_container_width=True
    )

    if st.button("Analyze Image", type="primary"):

        try:
            with st.spinner("Analyzing retinal image..."):

                image_tensor = transform(image).unsqueeze(0)

                with torch.no_grad():
                    features = resnet(image_tensor)
                    features = features.numpy()

                reduced_features = pca.transform(features)

                prediction = int(
                    rf_model.predict(reduced_features)[0]
                )

                st.subheader("Prediction Result")
                st.success(LABELS[prediction])

                if hasattr(rf_model, "predict_proba"):
                    probabilities = rf_model.predict_proba(
                        reduced_features
                    )[0]

                    st.write("Class probabilities:")
                    for class_id, probability in zip(
                        rf_model.classes_, probabilities
                    ):
                        st.write(
                            f"{LABELS[int(class_id)]}: "
                            f"{probability * 100:.2f}%"
                        )

        except Exception as e:
            st.error(f"Prediction failed: {e}")

st.warning(
    "This AI tool is for educational and research purposes only. "
    "It is not a medical diagnosis. Consult an eye specialist."
)
