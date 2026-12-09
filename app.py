import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="AI Fraud Detection Dashboard",
    page_icon="💳",
    layout="wide"
)

# --------------------------------
# 2. Dashboard Title
# --------------------------------

st.title("💳 AI Credit Card Fraud Detection System")

st.markdown("""
**Advanced Fraud Detection Using Deep Learning Autoencoders**

Detect unusual credit card transactions using reconstruction error.
""")

st.divider()

# --------------------------------
# 3. Load Model
# --------------------------------

@st.cache_resource
def load_fraud_model():

    model = load_model("artifacts/autoencoder.keras")

    scaler = joblib.load("artifacts/scaler.pkl")

    threshold = joblib.load("artifacts/threshold.pkl")

    return model, scaler, threshold


try:

    model, scaler, threshold = load_fraud_model()

    st.success("Autoencoder Model Loaded Successfully!")

except Exception as e:

    st.error(f"Model Loading Error: {e}")

    st.stop()


# --------------------------------
# 4. Model Information
# --------------------------------

st.info(f"Detection Threshold: {threshold:.6f}")

st.divider()

# --------------------------------
# 5. Dataset Upload
# --------------------------------

st.subheader("📁 Upload Credit Card Dataset")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)


if uploaded_file is not None:

    try:

        df = pd.read_csv(uploaded_file)

        st.subheader("Dataset Preview")

        st.dataframe(df.head())

        st.write("Dataset Shape:", df.shape)

        # --------------------------------
        # 6. Feature Selection
        # --------------------------------

        feature_columns = [
            f"V{i}" for i in range(1, 29)
        ] + ["Amount"]

        missing_columns = [
            col for col in feature_columns
            if col not in df.columns
        ]

        if missing_columns:

            st.error(
                "Missing columns: "
                + ", ".join(missing_columns)
            )

            st.stop()

        features = df[feature_columns].copy()

        features = features.apply(
            pd.to_numeric,
            errors="coerce"
        )

        if features.isnull().values.any():

            st.error("Invalid or missing feature values.")

            st.stop()

        # --------------------------------
        # 7. Scaling
        # --------------------------------

        scaled_data = scaler.transform(features)

        # --------------------------------
        # 8. Prediction
        # --------------------------------

        reconstructed = model.predict(
            scaled_data,
            verbose=0
        )

        errors = np.mean(
            np.square(scaled_data - reconstructed),
            axis=1
        )

        predictions = (
            errors > threshold
        ).astype(int)

        # --------------------------------
        # 9. Results
        # --------------------------------

        results = df.copy()

        results["Reconstruction_Error"] = errors

        results["Prediction"] = np.where(
            predictions == 1,
            "Potential Fraud",
            "Normal"
        )

        total = len(results)

        fraud_count = int(predictions.sum())

        normal_count = total - fraud_count

        fraud_percentage = (
            fraud_count / total
        ) * 100 if total else 0

        # --------------------------------
        # 10. Main Metrics
        # --------------------------------

        st.divider()

        st.header("📊 Fraud Detection Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Transactions",
            f"{total:,}"
        )

        col2.metric(
            "Normal Transactions",
            f"{normal_count:,}"
        )

        col3.metric(
            "Potential Fraud",
            f"{fraud_count:,}"
        )

        col4.metric(
            "Predicted Fraud %",
            f"{fraud_percentage:.2f}%"
        )

        # --------------------------------
        # 11. Pie Chart
        # --------------------------------

        st.subheader("🥧 Transaction Distribution")

        fig, ax = plt.subplots(figsize=(6, 5))

        ax.pie(
            [normal_count, fraud_count],
            labels=["Normal", "Potential Fraud"],
            autopct="%1.2f%%",
            startangle=90
        )

        ax.set_title("Normal vs Potential Fraud")

        st.pyplot(fig)

        # --------------------------------
        # 12. Reconstruction Error
        # --------------------------------

        st.subheader("📈 Reconstruction Error Analysis")

        fig, ax = plt.subplots(figsize=(10, 4))

        ax.hist(
            errors,
            bins=50
        )

        ax.axvline(
            threshold,
            linestyle="--",
            label="Fraud Threshold"
        )

        ax.set_xlabel("Reconstruction Error")

        ax.set_ylabel("Transaction Count")

        ax.set_title("Reconstruction Error Distribution")

        ax.legend()

        st.pyplot(fig)

        # --------------------------------
        # 13. Actual vs Predicted Evaluation
        # --------------------------------

        if "Class" in df.columns:

            st.header("🎯 Actual vs Predicted Evaluation")

            y_true = df["Class"].astype(int)

            accuracy = accuracy_score(
                y_true,
                predictions
            )

            precision = precision_score(
                y_true,
                predictions,
                zero_division=0
            )

            recall = recall_score(
                y_true,
                predictions,
                zero_division=0
            )

            f1 = f1_score(
                y_true,
                predictions,
                zero_division=0
            )

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Accuracy", f"{accuracy:.4f}")

            c2.metric("Precision", f"{precision:.4f}")

            c3.metric("Recall", f"{recall:.4f}")

            c4.metric("F1 Score", f"{f1:.4f}")

            # Confusion Matrix

            cm = confusion_matrix(
                y_true,
                predictions
            )

            fig, ax = plt.subplots(figsize=(6, 5))

            display = ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=["Normal", "Fraud"]
            )

            display.plot(
                ax=ax,
                values_format="d"
            )

            ax.set_title("Confusion Matrix")

            st.pyplot(fig)

        # --------------------------------
        # 14. Prediction Table
        # --------------------------------

        st.header("📋 Transaction Prediction Details")

        st.dataframe(
            results,
            use_container_width=True
        )

        # --------------------------------
        # 15. Download Results
        # --------------------------------

        csv = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Fraud Detection Results",
            data=csv,
            file_name="fraud_detection_results.csv",
            mime="text/csv"
        )

        st.success(
            "Fraud Detection Completed Successfully!"
        )

    except Exception as e:

        st.error(f"Processing Error: {e}")

else:

    st.warning(
        "Please upload your credit card CSV dataset."
    )


# --------------------------------
# 16. Footer
# --------------------------------

st.divider()

st.markdown("""
**Developed using:** Python | TensorFlow | Keras |
Scikit-learn | Pandas | NumPy | Streamlit
""")