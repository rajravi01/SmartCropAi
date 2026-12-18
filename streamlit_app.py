"""
SmartCrop AI — Streamlit Interactive Application
Run with: streamlit run streamlit_app.py
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "smart_crop_rf.pkl"
METRICS_PATH = ROOT / "results" / "metrics.json"

if not MODEL_PATH.exists():
    import train
    train.main()

with open(MODEL_PATH, "rb") as f:
    MODEL = pickle.load(f)

METRICS = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}

st.set_page_config(page_title="SmartCrop AI — Crop Recommendation", page_icon="🌱", layout="wide")
st.title("🌱 AI-Based Smart Crop Recommendation System")
st.caption("Doomsnight: ML Sprint 2026 | Tier 1 (Easy) — Problem Statement 02 | Preliminary Decision-Support Prototype")

col1, col2 = st.columns([1.15, 1.0])

with col1:
    st.subheader("1. Enter Soil & Weather Inputs")
    c1, c2, c3 = st.columns(3)
    N = c1.number_input("Nitrogen (N, kg/ha)", min_value=0.0, max_value=200.0, value=80.0, step=1.0)
    P = c2.number_input("Phosphorus (P, kg/ha)", min_value=0.0, max_value=200.0, value=48.0, step=1.0)
    K = c3.number_input("Potassium (K, kg/ha)", min_value=0.0, max_value=250.0, value=40.0, step=1.0)

    c4, c5 = st.columns(2)
    temperature = c4.number_input("Temperature (°C)", min_value=0.0, max_value=55.0, value=24.5, step=0.5)
    humidity = c5.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=82.0, step=1.0)

    c6, c7 = st.columns(2)
    ph = c6.number_input("Soil pH", min_value=2.0, max_value=11.0, value=6.4, step=0.1)
    rainfall = c7.number_input("Rainfall (mm)", min_value=0.0, max_value=400.0, value=225.0, step=5.0)

    run_btn = st.button("Predict Suitable Crops", type="primary", use_container_width=True)

with col2:
    st.subheader("2. Recommendation & Explanation")
    if run_btn:
        res = MODEL.recommend({
            "N": N, "P": P, "K": K,
            "temperature": temperature, "humidity": humidity,
            "ph": ph, "rainfall": rainfall,
        })
        for w in res["validation_warnings"]:
            st.warning(w)
        st.success(f"Top Recommended Crop: **{res['recommended_crop']}**")
        st.markdown("**Top 3 Candidate Crops (Model Suitability Scores):**")
        for item in res["top_3"]:
            st.progress(min(int(item["model_score"]), 100), text=f"{item['crop']} — Score: {item['model_score']}%")
        st.markdown("**Closest Matching Soil & Weather Inputs:**")
        for m in res["key_matching_inputs"]:
            st.write(f"• {m}")
        st.info(res["responsible_use_note"])
    else:
        st.info("Enter soil nutrients and local weather values on the left, then click **Predict Suitable Crops**.")

if METRICS:
    st.divider()
    rf_m = METRICS.get("random_forest", {})
    st.markdown(
        f"**Model Benchmark (22 Crops, n=440 Held-Out Test):** "
        f"Random Forest Accuracy `{rf_m.get('accuracy')}%` | Top-3 Accuracy `{rf_m.get('top3_accuracy')}%` | "
        f"Gaussian NB Accuracy `{METRICS.get('gaussian_nb', {}).get('accuracy')}%`"
    )
