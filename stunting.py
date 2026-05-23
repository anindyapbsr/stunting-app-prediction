import streamlit as st
import pickle
import numpy as np

# =============================
# LOAD MODEL & ENCODER
# =============================
with open("savemodel_full.pkl", "rb") as f:
    saved = pickle.load(f)

model = saved["model"]
label_encoder_status = saved["label_encoder_status"]
label_encoder_gender = saved["label_encoder_gender"]

st.title("🧒 Prediksi Status Gizi Balita (Stunting Detection)")
st.write("Aplikasi ini menggunakan model **Decision Tree** hasil penelitian untuk memprediksi status gizi balita berdasarkan umur, jenis kelamin, dan tinggi badan.")

# =============================
# INPUT DATA DARI USER
# =============================
col1, col2 = st.columns(2)

with col1:
    umur = st.number_input("Umur Balita (bulan)", min_value=0, max_value=60, value=24)

with col2:
    tinggi = st.number_input("Tinggi Badan (cm)", min_value=30.0, max_value=150.0, value=80.0)

jenis_kelamin = st.radio("Jenis Kelamin", ["laki-laki", "perempuan"])

# =============================
# PREDIKSI MODEL
# =============================
if st.button("Prediksi Status Gizi"):
    gender_encoded = label_encoder_gender.transform([jenis_kelamin])[0]
    input_data = np.array([[umur, tinggi, gender_encoded]])
    pred = model.predict(input_data)
    hasil = label_encoder_status.inverse_transform(pred)[0]

    st.subheader("Hasil Prediksi:")
    if hasil.lower() in ["stunted", "severely stunted"]:
        st.error(f"🚨 Status Gizi: **{hasil.upper()}** — Balita berisiko stunting.")
    elif hasil.lower() == "normal":
        st.success(f"✅ Status Gizi: **{hasil.upper()}** — Pertumbuhan normal.")
    else:
        st.info(f"📈 Status Gizi: **{hasil.upper()}** — Pertumbuhan di atas rata-rata.")

# =============================
# FOOTER
# =============================
st.markdown("---")
st.caption("© 2025 — Sistem Prediksi Stunting | Model: Decision Tree + GridSearchCV")
