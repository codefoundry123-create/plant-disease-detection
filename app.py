import streamlit as st
from PIL import Image
from src.predict import predict_image

st.set_page_config(page_title="Tomato Leaf Classifier", page_icon="🍃")
st.title("🍃 Tomato Leaf Disease Classifier")
st.caption("Educational demonstration. Predictions can be unreliable on field photos.")
model_name = st.selectbox("Choose model", ["mobilenetv2", "cnn"])
upload = st.file_uploader("Upload a tomato leaf image", type=["jpg", "jpeg", "png"])
if upload:
    image = Image.open(upload).convert("RGB")
    st.image(image, caption="Uploaded leaf", use_container_width=True)
    if st.button("Classify"):
        try:
            label, confidence = predict_image(image, model_name)
            st.subheader("Prediction: " + label.replace("_", " ").title())
            st.write(f"Model confidence: {confidence:.1%}")
        except FileNotFoundError as exc:
            st.error(str(exc))
