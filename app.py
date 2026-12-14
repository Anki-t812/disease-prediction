"""Streamlit web app for the disease prediction model.

Run locally:
    streamlit run app.py
"""
import streamlit as st

from data_utils import get_symptom_list, load_dataset
from predict import predict_disease


@st.cache_data
def symptoms():
    return get_symptom_list(load_dataset())


st.set_page_config(page_title="Disease Prediction", page_icon="🩺")
st.title("Disease Prediction from Symptoms")
st.warning(
    "This is a student project for education only. It is not a medical "
    "diagnosis. See a doctor for any health concern."
)

selected = st.multiselect(
    "Select your symptoms",
    options=symptoms(),
    format_func=lambda s: s.replace("_", " "),
)

if st.button("Predict"):
    if not selected:
        st.error("Please select at least one symptom.")
    else:
        result = predict_disease(selected)
        st.success(f"Predicted disease: **{result}**")