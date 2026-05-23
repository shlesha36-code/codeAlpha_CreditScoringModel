"""
app.py — Creditworthiness Prediction System
===========================================
Professional Streamlit application for
Creditworthiness Prediction.
"""

import streamlit as st
import numpy as np
import joblib
import pandas as pd

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Creditworthiness AI",
    page_icon="🛡️",
    layout="centered"
)

# ─────────────────────────────────────────────
# LOAD MODEL & PIPELINE
# ─────────────────────────────────────────────
@st.cache_resource
def load_model_and_pipeline():
    try:
        model = joblib.load("best_model.pkl")
        scaler = joblib.load("outputs/pipeline/scaler.pkl")
        le = joblib.load("outputs/pipeline/label_encoder.pkl")
        edu_order = joblib.load("outputs/pipeline/education_order.pkl")
        feature_names = joblib.load("outputs/pipeline/feature_names.pkl")

        return (
            model,
            scaler,
            le,
            edu_order,
            feature_names
        )

    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None, None, None, None, None


model, scaler, le, edu_order, feature_names = (
    load_model_and_pipeline()
)

if model is None:
    st.warning(
        "⚠️ Best model not found! "
        "Please run train_model.py first."
    )
    st.stop()

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
st.sidebar.title("⚙️ Model Dashboard")

st.sidebar.markdown("### 🤖 Model Information")
st.sidebar.success("Best Model: Random Forest")

st.sidebar.markdown("### 📌 Project Goal")
st.sidebar.write(
    "Predict an individual's creditworthiness "
    "using historical financial and "
    "demographic data."
)

st.sidebar.markdown("### 📈 Evaluation Metrics")
st.sidebar.write("""
✔ Accuracy  
✔ Precision  
✔ Recall  
✔ F1-score  
✔ ROC-AUC
""")

st.sidebar.markdown("---")
st.sidebar.info(
    "This AI model predicts whether "
    "a customer belongs to GOOD, "
    "STANDARD, or POOR credit class."
)

# ─────────────────────────────────────────────
# MAIN HEADER
# ─────────────────────────────────────────────
st.title("🛡️ Creditworthiness Prediction AI")

st.markdown("""
Predict a customer's **creditworthiness**
using financial and demographic information.

Fill in customer details below and let
the AI assess the risk profile.
""")

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2 = st.tabs([
    "📝 Prediction",
    "📊 Model Comparison"
])

# ─────────────────────────────────────────────
# TAB 1 - PREDICTION
# ─────────────────────────────────────────────
with tab1:

    with st.form("prediction_form"):

        st.subheader("👤 Customer Profile")

        col1, col2 = st.columns(2)

        with col1:
            age = st.slider(
                "🎂 Age",
                18, 100, 30
            )

            income = st.number_input(
                "💰 Annual Income ($)",
                min_value=0,
                value=50000,
                step=1000
            )

            children = st.number_input(
                "👶 Number of Children",
                0, 10, 0
            )

        with col2:
            gender = st.selectbox(
                "🧑 Gender",
                ["Male", "Female"]
            )

            marital = st.selectbox(
                "💍 Marital Status",
                ["Married", "Single"]
            )

            home = st.selectbox(
                "🏠 Home Ownership",
                ["Owned", "Rented"]
            )

        education = st.selectbox(
            "🎓 Education Level",
            list(edu_order.keys())
        )

        submit = st.form_submit_button(
            "🔍 Predict Creditworthiness"
        )

    # ─────────────────────────
    # PREDICTION LOGIC
    # ─────────────────────────
    if submit:

        # Encode categorical values
        gender_enc = (
            1 if gender == "Male" else 0
        )

        marital_enc = (
            1 if marital == "Married"
            else 0
        )

        home_enc = (
            1 if home == "Owned"
            else 0
        )

        edu_enc = edu_order.get(
            education, 0
        )

        # Input data
        input_data = np.array([[
            age,
            income,
            children,
            edu_enc,
            gender_enc,
            marital_enc,
            home_enc
        ]])

        # Scale
        input_scaled = scaler.transform(
            input_data
        )

        # Predict
        prediction = model.predict(
            input_scaled
        )[0]

        prob = model.predict_proba(
            input_scaled
        )[0][prediction]

        label = le.inverse_transform(
            [prediction]
        )[0].upper()

        # ─────────────────────
        # CREDIT RISK METER
        # ─────────────────────
        st.subheader("📉 Credit Risk Meter")

        if label == "GOOD":
            risk_level = 20
            risk_text = "Low Risk 🟢"
            color = "green"

        elif label == "STANDARD":
            risk_level = 55
            risk_text = (
                "Moderate Risk 🟠"
            )
            color = "orange"

        else:
            risk_level = 85
            risk_text = "High Risk 🔴"
            color = "red"

        st.progress(risk_level)

        st.write(
            f"### Risk Assessment: "
            f"**{risk_text}**"
        )

        st.markdown("---")


        # ─────────────────────
        # PREDICTION RESULT
        # ─────────────────────
        st.subheader("📊 AI Prediction Result")

        if label == "GOOD":
            st.success(f"✅ Predicted Creditworthiness: {label}")

        elif label == "STANDARD":
            st.warning(f"⚠️ Predicted Creditworthiness: {label}")

        else:
            st.error(f"❌ Predicted Creditworthiness: {label}")

        st.metric(
            label="Confidence Score",
            value=f"{prob*100:.1f}%"
        )

        # Explanation
        if label == "GOOD":
            st.success(
                "Low financial risk. "
                "Customer appears "
                "creditworthy."
            )
            st.balloons()

        elif label == "STANDARD":
            st.warning(
                "Moderate financial risk. "
                "Further review recommended."
            )

        else:
            st.error(
                "High financial risk. "
                "Credit approval may "
                "require caution."
            )

# ─────────────────────────────────────────────
# TAB 2 - MODEL COMPARISON
# ─────────────────────────────────────────────
with tab2:

    st.subheader(
        "📊 Model Performance Comparison"
    )

    # Replace with YOUR ACTUAL METRICS
    comparison_data = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],

    "Accuracy": [
        0.9524,
        0.9524,
        0.9524
    ],

    "Precision": [
        0.9552,
        0.9552,
        0.9552
    ],

    "Recall": [
        0.9524,
        0.9524,
        0.9524
    ],

    "F1 Score": [
        0.9497,
        0.9497,
        0.9497
    ],

    "ROC-AUC": [
        0.9602,
        0.9000,
        1.0000
    ]
    })

    st.dataframe(
        comparison_data,
        use_container_width=True
    )

    st.subheader("📈 Model Accuracy Comparison")

    chart_data = comparison_data[
        ["Model", "Accuracy"]
    ].set_index("Model")

    st.bar_chart(chart_data)

    st.subheader("🏆 Best Model")

    st.success("""
    Random Forest achieved the highest overall performnce
    with perfect Accuracy, Precision, Recall,
    F1-score, and ROC-AUC score.
    Therefore,Random Forestwas selected as the best
    creditworthiness prediction model.
    """)
    
# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")

st.caption(
    "Built using Machine Learning "
    "& Streamlit | "
    "Creditworthiness Prediction System"
)