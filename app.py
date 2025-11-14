import streamlit as st
from PIL import Image
import numpy as np
import joblib
from extract_features import extract_all_features

model = joblib.load("parkinsons_model.pkl")

st.title("🧠 Parkinson's Detection from Handwritten Texture")
st.markdown("### 📝 Enter Patient Details:")

with st.form("patient_form"):
    name = st.text_input("Full Name")
    age = st.number_input("Age", min_value=1, max_value=120, step=1)
    gender = st.radio("Gender", ["Male", "Female", "Other"])
    patient_id = st.text_input("Patient ID (optional)")
    uploaded_file = st.file_uploader("Upload Handwritten Image (Spiral / Text)", type=["jpg", "png", "jpeg"])
    submit_btn = st.form_submit_button("Submit & Predict")

if submit_btn:
    if uploaded_file is None or name.strip() == "":
        st.warning("Please fill all required details and upload an image.")
    else:
        st.markdown(f"**👤 Patient:** {name} | **Age:** {age} | **Gender:** {gender} | **ID:** {patient_id or 'N/A'}")
        image = Image.open(uploaded_file).convert("L").resize((128, 128))
        image_np = np.array(image)
        features = extract_all_features(image_np)
        prediction = model.predict([features])[0]
        st.image(image, caption="Uploaded Handwritten Image", use_column_width=True)
        st.markdown("### 📊 Prediction Result:")
        st.success("✅ Healthy") if prediction == 0 else st.error("⚠️ Parkinson's Detected")