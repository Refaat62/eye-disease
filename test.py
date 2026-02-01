import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input
import pandas as pd
from io import BytesIO
from fpdf import FPDF
import os
import gdown


# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Eye Disease Classification",
    layout="centered"
)

# ================= CONFIG =================
MODEL_PATH = "eye_model.keras"
MODEL_URL = "https://drive.google.com/uc?id=1SbGdQeHuDy5OC5V7hT6wgGIkjKwP3QK6"
IMG_SIZE = 224
CONF_THRESHOLD = 70  # نسبة الثقة المطلوبة

CLASS_NAMES = ["Cataract", "Diabetic Retinopathy", "Glaucoma", "Normal"]

DETAILED_RECOMMENDATIONS = {
    "Cataract": {
        "Description": "Cataract is a clouding of the eye's natural lens, leading to blurry vision.",
        "Symptoms": [
            "Blurry or dim vision",
            "Difficulty seeing at night",
            "Sensitivity to light and glare",
            "Fading or yellowing of colors"
        ],
        "Next Steps": [
            "Visit an ophthalmologist for eye examination",
            "Discuss possibility of cataract surgery if needed",
            "Follow-up check-ups regularly"
        ],
        "Prevention": [
            "Wear sunglasses to protect eyes from UV rays",
            "Manage diabetes and overall health",
            "Avoid smoking"
        ]
    },
    "Diabetic Retinopathy": {
        "Description": "A diabetes complication that affects the eyes due to damage to blood vessels in the retina.",
        "Symptoms": [
            "Spots or dark strings floating in vision",
            "Blurred vision",
            "Impaired color vision",
            "Vision loss"
        ],
        "Next Steps": [
            "Control blood sugar levels",
            "Visit a retina specialist",
            "Laser treatment or injections if recommended"
        ],
        "Prevention": [
            "Regular eye exams for diabetics",
            "Maintain healthy lifestyle and diet",
            "Monitor blood sugar regularly"
        ]
    },
    "Glaucoma": {
        "Description": "A group of eye conditions that damage the optic nerve, often linked to high eye pressure.",
        "Symptoms": [
            "Loss of peripheral vision",
            "Tunnel vision in advanced stages",
            "Severe eye pain or headaches (in some types)"
        ],
        "Next Steps": [
            "Regular eye pressure check-ups",
            "Medications or surgery as prescribed by ophthalmologist",
            "Immediate consultation if sudden vision loss occurs"
        ],
        "Prevention": [
            "Regular eye exams, especially after age 40",
            "Exercise regularly",
            "Avoid prolonged steroid use unless prescribed"
        ]
    },
    "Normal": {
        "Description": "No signs of major eye disease detected.",
        "Symptoms": ["Vision appears normal"],
        "Next Steps": ["Maintain regular eye check-ups every 1-2 years"],
        "Prevention": [
            "Healthy diet rich in vitamins A, C, E",
            "Protect eyes from UV rays",
            "Avoid smoking"
        ]
    }
}

# ================= LOAD MODEL =================
@st.cache_resource
def load_eye_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading model... ⬇️"):
            gdown.download(
                MODEL_URL,
                MODEL_PATH,
                quiet=False
            )

    model = load_model(MODEL_PATH)
    dummy = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    model.predict(dummy)  # warm-up
    return model

with st.spinner("Loading model, please wait ⏳"):
    model = load_eye_model()

# ================= UI =================
st.title("👁️ Eye Disease Classification")
st.markdown("""
Upload an eye image and the model will predict the disease.

⚠️ **This application is for educational purposes only and is not a medical diagnosis.**
""")

# ================= IMAGE UPLOAD =================
uploaded_file = st.file_uploader("Upload Eye Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image")
    except Exception as e:
        st.error(f"Error loading image: {e}")
        st.stop()

    # ================= PREPROCESS =================
    img = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img, dtype=np.float32)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    # ================= PREDICTION =================
    with st.spinner("Predicting..."):
        preds = model.predict(img_array)
    
    class_idx = np.argmax(preds)
    confidence = np.max(preds) * 100
    prediction = CLASS_NAMES[class_idx]

    # ================= CONFIDENCE THRESHOLD =================
    if confidence < CONF_THRESHOLD:
        st.warning(f" Model confidence is low ({confidence:.2f}%). Please consult a specialist for accurate diagnosis.")
    else:
        st.success(f" Prediction: **{prediction}**")
        st.info(f" Confidence: **{confidence:.2f}%**")

    # ================= BAR CHART =================
    st.subheader("Class Probabilities")
    prob_df = pd.DataFrame({
        "Class": CLASS_NAMES,
        "Probability (%)": preds[0]*100
    }).sort_values(by="Probability (%)", ascending=False)
    st.bar_chart(prob_df.set_index("Class"))

    # ================= DETAILED RECOMMENDATION =================
    st.subheader("Detailed Recommendation")
    rec = DETAILED_RECOMMENDATIONS[prediction]
    with st.expander("View detailed recommendation for this condition"):
        st.markdown(f"**Description:** {rec['Description']}")
        st.markdown("**Symptoms:**")
        for s in rec["Symptoms"]:
            st.markdown(f"* {s}")
        st.markdown("**Next Steps:**")
        for n in rec["Next Steps"]:
            st.markdown(f"* {n}")
        st.markdown("**Prevention Tips:**")
        for p in rec["Prevention"]:
            st.markdown(f"* {p}")

    # ================= PDF REPORT =================
    def generate_pdf():
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", "B", 16)
        pdf.cell(0, 10, "Eye Disease Classification Report", ln=True, align="C")
        pdf.ln(10)
        
        img_buffer = BytesIO()
        image.save(img_buffer, format="PNG")
        img_buffer.seek(0)
        pdf.image(img_buffer, x=60, w=90)
        pdf.ln(10)

        pdf.set_font("Arial", "", 12)
        fixed_width = 180

        pdf.cell(0, 10, f"Prediction: {prediction}", ln=True)
        pdf.cell(0, 10, f"Confidence: {confidence:.2f}%", ln=True)
        pdf.ln(5)

        pdf.set_font("Arial", "B", 12)
        pdf.multi_cell(fixed_width, 8, "Detailed Recommendation")
        pdf.set_font("Arial", "", 12)

        pdf.multi_cell(fixed_width, 8, f"Description:\n{rec['Description']}")
        pdf.ln(2)

        pdf.multi_cell(fixed_width, 8, "Symptoms:")
        for s in rec['Symptoms']:
            pdf.multi_cell(fixed_width, 8, f"* {s}")
        pdf.ln(2)

        pdf.multi_cell(fixed_width, 8, "Next Steps:")
        for n in rec['Next Steps']:
            pdf.multi_cell(fixed_width, 8, f"* {n}")
        pdf.ln(2)

        pdf.multi_cell(fixed_width, 8, "Prevention Tips:")
        for p in rec['Prevention']:
            pdf.multi_cell(fixed_width, 8, f"* {p}")
        pdf.ln(2)

        pdf.multi_cell(fixed_width, 8, "Class Probabilities:")
        for i, cls in enumerate(CLASS_NAMES):
            pdf.multi_cell(fixed_width, 8, f"{cls}: {preds[0][i]*100:.2f}%")

        pdf_output = BytesIO()
        pdf.output(pdf_output)
        pdf_output.seek(0)
        return pdf_output

    pdf_file = generate_pdf()
    st.download_button(
        label=" Download PDF Report",
        data=pdf_file,
        file_name="eye_report.pdf",
        mime="application/pdf"
    )
