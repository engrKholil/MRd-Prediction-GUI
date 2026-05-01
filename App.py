# =====================================
# MRd Prediction GUI (Final Professional Version)
# Top 10 Features + Banner Image
# =====================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# =====================================
# Page setup
# =====================================
st.set_page_config(
    page_title="MRd Prediction App",
    page_icon="🏗️",
    layout="wide"
)

# =====================================
# Paths (robust)
# =====================================
BASE_DIR = os.path.dirname(__file__)

MODEL_PATH = os.path.join(BASE_DIR, "models", "final_ET.joblib")
PREPROCESSOR_PATH = os.path.join(BASE_DIR, "models", "final_preprocessor.joblib")
FEATURES_PATH = os.path.join(BASE_DIR, "models", "final_top10_features.joblib")
IMAGE_PATH = os.path.join(BASE_DIR, "FEP.png")

# =====================================
# Load model files
# =====================================
@st.cache_resource
def load_files():
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    top_features = joblib.load(FEATURES_PATH)
    return model, preprocessor, top_features

model, preprocessor, top_features = load_files()

# =====================================
# Custom CSS
# =====================================
st.markdown("""
<style>
.big-title {
    font-size: 34px;
    font-weight: 700;
    color: #1f3b57;
}
.sub-title {
    font-size: 18px;
    color: #4a4a4a;
}
.metric-card {
    background-color: white;
    padding: 25px;
    border-radius: 18px;
    box-shadow: 0 4px 14px rgba(0,0,0,0.08);
    text-align: center;
}
.prediction-value {
    font-size: 42px;
    font-weight: 700;
    color: #0b6e4f;
}
</style>
""", unsafe_allow_html=True)

# =====================================
# Banner Image
# =====================================
if os.path.exists(IMAGE_PATH):
    st.image(IMAGE_PATH, use_container_width=True)

# =====================================
# Header
# =====================================
st.markdown('<div class="big-title">Moment Resistance Prediction (MRd)</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Top-10 feature-based prediction using tuned Extra Trees model</div>',
    unsafe_allow_html=True
)

st.divider()

# =====================================
# Sidebar
# =====================================
with st.sidebar:
    st.header("Model Info")
    st.write("Model: Extra Trees")
    st.write("Inputs: Top 10 features")
    st.write("Target: MRd")

# =====================================
# Input Section (Top 10 Features)
# =====================================
st.subheader("Input Parameters (Top 10 Features)")

col1, col2, col3 = st.columns(3)

inputs = {}

for i, feature in enumerate(top_features):
    default = 10.0

    if i % 3 == 0:
        inputs[feature] = col1.number_input(feature, value=default)
    elif i % 3 == 1:
        inputs[feature] = col2.number_input(feature, value=default)
    else:
        inputs[feature] = col3.number_input(feature, value=default)

# =====================================
# Create full input (IMPORTANT)
# =====================================
# You must match original training columns
full_columns = preprocessor.feature_names_in_

input_full = pd.DataFrame(np.zeros((1, len(full_columns))), columns=full_columns)

for f in top_features:
    if f in input_full.columns:
        input_full[f] = inputs[f]

# =====================================
# Prediction
# =====================================
st.divider()

if st.button("Predict MRd", use_container_width=True):

    input_processed = preprocessor.transform(input_full)

    # Feature selection
    final_feature_names = (
        list(full_columns)
    )

    selected_idx = [final_feature_names.index(f) for f in top_features]
    input_selected = input_processed[:, selected_idx]

    prediction = model.predict(input_selected)[0]

    st.markdown(f"""
    <div class="metric-card">
        <div style="font-size:22px;">Predicted MRd</div>
        <div class="prediction-value">{prediction:.3f}</div>
        <div style="font-size:18px;">kN·m</div>
    </div>
    """, unsafe_allow_html=True)

    st.success("Prediction completed")

    with st.expander("Input Summary"):
        st.write(inputs)

# =====================================
# Footer
# =====================================
st.divider()
st.caption("ML-based MRd prediction | Research GUI")

# =====================================
# Batch Prediction from Excel
# =====================================

st.divider()
st.subheader("Batch Prediction from Excel File")

uploaded_file = st.file_uploader(
    "Upload Excel file for batch MRd prediction",
    type=["xlsx"]
)

if uploaded_file is not None:

    batch_data = pd.read_excel(uploaded_file)

    st.write("Uploaded data preview:")
    st.dataframe(batch_data.head(), use_container_width=True)

    if st.button("Predict All IDs", use_container_width=True):

        # Keep ID column if available
        id_col = None
        for col in ["ID", "Id", "id", "Model ID", "Specimen ID"]:
            if col in batch_data.columns:
                id_col = col
                break

        # Create full input dataframe using original training columns
        full_columns = preprocessor.feature_names_in_
        batch_full = pd.DataFrame(
            np.zeros((len(batch_data), len(full_columns))),
            columns=full_columns
        )

        # Fill available columns from uploaded Excel
        for col in full_columns:
            if col in batch_data.columns:
                batch_full[col] = batch_data[col]

        # Preprocess
        batch_processed = preprocessor.transform(batch_full)

        # Select top 10 features
        final_feature_names = list(full_columns)
        selected_idx = [final_feature_names.index(f) for f in top_features]
        batch_selected = batch_processed[:, selected_idx]

        # Predict
        predictions = model.predict(batch_selected)

        # Output dataframe
        output_df = batch_data.copy()
        output_df["Predicted_MRd"] = predictions

        st.success("Batch prediction completed successfully.")
        st.dataframe(output_df, use_container_width=True)

        # Download Excel
        output_file = "Batch_MRd_Prediction_Result.xlsx"
        output_df.to_excel(output_file, index=False)

        with open(output_file, "rb") as f:
            st.download_button(
                label="Download Prediction Results",
                data=f,
                file_name="Batch_MRd_Prediction_Result.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )