import streamlit as st
import numpy as np
import pickle

# ===== LOAD MODEL (.pkl) =====
with open("xgboost_depresi.pkl", "rb") as f:
    model = pickle.load(f)

st.title("Prediksi Depresi Mahasiswa")

st.write("Masukkan data berikut:")

# ===== INPUT USER =====
Gender = st.selectbox("Gender", ["Male", "Female"])
Age = st.number_input("Age", min_value=15, max_value=60, value=25)

Academic_Pressure = st.slider("Academic Pressure", 0, 5, 3)
CGPA = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=7.0)

Study_Satisfaction = st.slider("Study Satisfaction", 1, 5, 3)

Sleep = st.selectbox(
    "Sleep Duration",
    ["Less than 5 hours", "5-6 hours", "7-8 hours", "More than 8 hours"]
)

Suicidal = st.selectbox(
    "Have you ever had suicidal thoughts ?", ["Yes", "No"]
)

# ===== ENCODING (SESUAI TRAINING) =====
gender_map = {"Male": 1, "Female": 0}

sleep_map = {
    "Less than 5 hours": 0,
    "5-6 hours": 1,
    "7-8 hours": 2,
    "More than 8 hours": 3
}

yesno_map = {"Yes": 1, "No": 0}

# ===== DATA FINAL (HARUS 7 FITUR) =====
input_data = np.array([[
    gender_map[Gender],
    Age,
    Academic_Pressure,
    CGPA,
    Study_Satisfaction,
    sleep_map[Sleep],
    yesno_map[Suicidal]
]])

# ===== PREDIKSI =====
if st.button("Prediksi"):
    hasil = model.predict(input_data)

    if hasil[0] == 1:
        st.error("Terindikasi Depresi")
    else:
        st.success("Tidak Depresi")