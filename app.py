import json
import pickle
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🩺",
    layout="wide"
)

# ---------------------------------
# 2. LOAD MODEL AND PROJECT INFO
# ---------------------------------

@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        return pickle.load(file)

@st.cache_data
def load_info():
    with open("project_info.json", "r") as file:
        return json.load(file)

model = load_model()
info = load_info()

# ---------------------------------
# 3. PROJECT TITLE
# ---------------------------------

st.title("🩺 Breast Cancer Prediction System")

st.write(
    "Machine Learning application using the "
    "Wisconsin Diagnostic Breast Cancer dataset."
)

st.warning(
    "Educational use only. This application is not a "
    "medical diagnostic tool. Do not use its output for "
    "medical decisions. Consult a qualified healthcare professional."
)

st.divider()

# ---------------------------------
# 4. PATIENT MEASUREMENT INPUTS
# ---------------------------------

st.header("📋 Enter Measurement Values")

st.caption(
    "Default values are training-set means for demonstration, "
    "not actual patient measurements."
)

names = info["features"]
medians = info["medians"]
mins = info["minimums"]
maxs = info["maximums"]

with st.form("prediction_form"):

    values = []

    cols = st.columns(3)

    for i, name in enumerate(names):

        with cols[i % 3]:

            value = st.number_input(
                name.replace("_", " ").title(),
                min_value=float(mins[i]),
                max_value=float(maxs[i]),
                value=float(medians[i]),
                format="%.4f",
                key=f"feature_{i}"
            )

            values.append(value)

    submitted = st.form_submit_button(
        "🔍 Predict",
        type="primary",
        use_container_width=True
    )

# ---------------------------------
# 5. PREDICTION
# ---------------------------------

if submitted:

    row = np.array(values, dtype=float).reshape(1, -1)

    prediction = int(model.predict(row)[0])

    probabilities = model.predict_proba(row)[0]

    label = info["target_names"][prediction].title()

    score = float(probabilities[prediction]) * 100

    st.divider()

    st.header("📌 Prediction Result")

    if label.lower() == "malignant":

        st.error(f"Model Classification: {label}")

    else:

        st.success(f"Model Classification: {label}")

    st.metric(
        "Model score for predicted class",
        f"{score:.2f}%"
    )

    st.caption(
        "This is a model output score, not a medical "
        "probability or diagnosis."
    )

# ---------------------------------
# 6. MODEL PERFORMANCE
# ---------------------------------

st.divider()

st.header("📊 Model Performance Dashboard")

metrics = info["metrics"]

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "Accuracy",
    f"{metrics['accuracy'] * 100:.2f}%"
)

col2.metric(
    "Precision",
    f"{metrics['precision'] * 100:.2f}%"
)

col3.metric(
    "Recall",
    f"{metrics['recall'] * 100:.2f}%"
)

col4.metric(
    "F1 Score",
    f"{metrics['f1_score'] * 100:.2f}%"
)

col5.metric(
    "ROC-AUC",
    f"{metrics['roc_auc'] * 100:.2f}%"
)

st.caption(
    "Precision, recall and F1-score are calculated for "
    "the malignant class. All metrics are test-set results."
)

# ---------------------------------
# 7. ALGORITHM COMPARISON
# ---------------------------------

st.divider()

st.header("🤖 Machine Learning Algorithm Comparison")

comparison = info["model_comparison"]

comparison_data = []

for name, result in comparison.items():

    comparison_data.append({
        "Algorithm": name,
        "Accuracy (%)": round(result["accuracy"] * 100, 2),
        "Precision (%)": round(result["precision"] * 100, 2),
        "Recall (%)": round(result["recall"] * 100, 2),
        "F1 Score (%)": round(result["f1_score"] * 100, 2),
        "ROC-AUC (%)": round(result["roc_auc"] * 100, 2)
    })

df = pd.DataFrame(comparison_data)

st.dataframe(
    df,
    use_container_width=True,
    hide_index=True
)

st.subheader("Accuracy Comparison")

chart_data = df.set_index("Algorithm")[["Accuracy (%)"]]

st.bar_chart(chart_data)

# ---------------------------------
# 8. ABOUT PROJECT
# ---------------------------------

st.divider()

with st.expander("📖 About This Project"):

    st.write("**Project:** Breast Cancer Prediction")

    st.write("**Internship:** CodeAlpha Machine Learning")

    st.write("**Task:** Task 4 - Disease Prediction from Medical Data")

    st.write("**Dataset:** Wisconsin Diagnostic Breast Cancer")

    st.write(
        "**Algorithms:** Logistic Regression, "
        "Random Forest and SVM"
    )

    st.write(
        "**Preprocessing:** Median imputation and "
        "feature standardization where applicable."
    )

    st.write(
        "**Evaluation:** Accuracy, Precision, Recall, "
        "F1-score and ROC-AUC."
    )

    st.info(
        "This project is developed for educational "
        "and internship purposes only."
    )

# ---------------------------------
# 9. FOOTER
# ---------------------------------

st.divider()

st.caption(
    "Developed as part of CodeAlpha Machine Learning Internship | "
    "Educational demonstration only."
)