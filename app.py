import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="CGPA → Package Predictor",
    page_icon="🎓",
    layout="centered"
)

# ------------------ LOAD MODEL ------------------
@st.cache_resource
def load_model():
    return joblib.load("regression_model.joblib")

model = load_model()

# ------------------ SIDEBAR ------------------
st.sidebar.title("⚙️ App Controls")
live_mode = st.sidebar.toggle("🔁 Live Prediction", value=False)
show_chart = st.sidebar.checkbox("📊 Show Regression Chart", value=True)
show_details = st.sidebar.checkbox("🧠 Show Explanation", value=True)

st.sidebar.divider()
st.sidebar.info(
    "This ML model predicts **placement package** based on CGPA.\n\n"
    "Use sliders or number input for precision."
)

# ------------------ MAIN TITLE ------------------
st.title("🎓 CGPA → Package Prediction")
st.caption("Machine Learning Regression | Placement Forecasting")

st.divider()

# ------------------ INPUT SECTION ------------------
st.subheader("📌 Enter Your CGPA")

col1, col2 = st.columns([2, 1])

with col1:
    cgpa = st.slider(
        "CGPA (0.0 – 10.0)",
        0.0, 10.0, 7.0, 0.01
    )

with col2:
    cgpa = st.number_input(
        "Exact CGPA",
        0.0, 10.0, float(cgpa), 0.01
    )

# ------------------ PREDICTION FUNCTION ------------------
def predict_package(cgpa_value):
    cgpa_array = np.array([[cgpa_value]])
    pred = model.predict(cgpa_array)
    rupees = float(pred.ravel()[0])
    lpa = rupees / 100000
    return rupees, lpa

# ------------------ TRIGGER ------------------
run_prediction = live_mode or st.button("🚀 Predict Package")

if run_prediction:
    with st.spinner("🔍 Predicting package..."):
        package, package_lpa = predict_package(cgpa)

    # ------------------ METRICS ------------------
    st.subheader("📈 Prediction Result")

    m1, m2 = st.columns(2)
    m1.metric("💼 Package (₹)", f"{package:,.0f}")
    m2.metric("📊 Package (LPA)", f"{package_lpa:.2f}")

    # ------------------ EXPLANATION ------------------
    if show_details:
        if package_lpa >= 10:
            level = "🔥 Excellent placement potential"
        elif package_lpa >= 6:
            level = "✅ Strong placement range"
        elif package_lpa >= 3:
            level = "⚠️ Average placement range"
        else:
            level = "📉 Entry-level placement range"

        st.info(
            f"Based on your CGPA of **{cgpa}**, the model predicts a "
            f"package of around **{package_lpa:.2f} LPA**.\n\n"
            f"**Assessment:** {level}"
        )

    # ------------------ CHART ------------------
    if show_chart:
        st.subheader("📊 CGPA vs Predicted Package Trend")

        cgpa_range = np.linspace(0, 10, 50).reshape(-1, 1)
        predicted_packages = model.predict(cgpa_range).ravel() / 100000

        df = pd.DataFrame({
            "CGPA": cgpa_range.ravel(),
            "Predicted Package (LPA)": predicted_packages
        })

        fig, ax = plt.subplots()
        ax.plot(df["CGPA"], df["Predicted Package (LPA)"], label="Model Trend")
        ax.scatter(cgpa, package_lpa, color="red", s=90, label="Your CGPA")
        ax.set_xlabel("CGPA")
        ax.set_ylabel("Package (LPA)")
        ax.set_title("Predicted Placement Trend")
        ax.legend()
        ax.grid(alpha=0.3)

        st.pyplot(fig)

# ------------------ MODEL INFO ------------------
with st.expander("ℹ️ Model Information"):
    st.write("""
    - **Model Type:** Regression  
    - **Input Feature:** CGPA  
    - **Output:** Expected Placement Package  
    - **Use Case:** Academic performance → placement estimation  
    - **Note:** Predictions are indicative, not guarantees
    """)

# ------------------ FOOTER ------------------
st.divider()
st.caption("🚀 Built with Streamlit, NumPy & Scikit-Learn | Portfolio ML App")
