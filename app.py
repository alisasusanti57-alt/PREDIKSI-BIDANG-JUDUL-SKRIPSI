import streamlit as st
import joblib
import re
import time
import os
import numpy as np

from tensorflow.keras.models import load_model

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# =====================================================
# CONFIG
# =====================================================
st.set_page_config(
    page_title="Klasifikasi Judul Skripsi",
    page_icon="🎓",
    layout="wide"
)

# =====================================================
# LOAD MODEL
# =====================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "model.keras")
TFIDF_PATH = os.path.join(BASE_DIR, "tfidf.joblib")

try:
    model = load_model(MODEL_PATH)
    tfidf = joblib.load(TFIDF_PATH)
except Exception as e:
    st.error(f"Gagal load model / TF-IDF:\n{e}")
    st.stop()

# =====================================================
# NLP
# =====================================================
stopword = StopWordRemoverFactory().create_stop_word_remover()
stemmer = StemmerFactory().create_stemmer()

def preprocessing(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    text = stopword.remove(text)
    text = stemmer.stem(text)

    return text

# =====================================================
# UI
# =====================================================
st.title("🎓 Klasifikasi Judul Skripsi (KERAS ANN)")
st.caption("TF-IDF + Artificial Neural Network")

left, right = st.columns([1, 1])

with left:
    judul = st.text_area("Masukkan judul skripsi", height=180)
    btn = st.button("🚀 Prediksi")

with right:
    st.subheader("Hasil Prediksi")

    if btn:

        if judul.strip() == "":
            st.warning("Judul tidak boleh kosong")
            st.stop()

        with st.spinner("Memproses..."):
            time.sleep(1)

        clean = preprocessing(judul)

        try:
            X = tfidf.transform([clean]).toarray()

            pred = model.predict(X, verbose=0)[0][0]

            # =================================================
            # CLASSIFICATION
            # =================================================
            if pred >= 0.5:
                label = "NON STEM"
                confidence = pred
            else:
                label = "STEM"
                confidence = 1 - pred

        except Exception as e:
            st.error(f"Error prediksi:\n{e}")
            st.stop()

        # =================================================
        # OUTPUT
        # =================================================
        if label == "STEM":
            st.success(f"Kategori: {label}")
        else:
            st.warning(f"Kategori: {label}")

        st.info(f"Confidence: {confidence*100:.2f}%")

        st.markdown("---")

        # =================================================
        # METRIC
        # =================================================
        c1, c2 = st.columns(2)

        c1.metric("STEM", f"{(1-pred)*100:.2f}%")
        c2.metric("NON STEM", f"{pred*100:.2f}%")

        # =================================================
        # PIE CHART
        # =================================================
        import plotly.express as px

        fig = px.pie(
            names=["STEM", "NON STEM"],
            values=[(1-pred)*100, pred*100],
            hole=0.6
        )

        st.plotly_chart(fig, use_container_width=True)

        # =================================================
        # GAUGE
        # =================================================
        import plotly.graph_objects as go

        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence * 100,
            title={"text": "Confidence"},
            gauge={"axis": {"range": [0, 100]}}
        ))

        st.plotly_chart(gauge, use_container_width=True)

        # =================================================
        # PREPROCESS
        # =================================================
        st.subheader("Hasil Preprocessing")
        st.code(clean)

        # =================================================
        # SUMMARY
        # =================================================
        st.info(
            f"Judul diklasifikasikan sebagai **{label}** "
            f"dengan confidence **{confidence*100:.2f}%**"
        )