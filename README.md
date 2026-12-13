# Breast Cancer Prediction – Machine Learning Mini Project

## Included files
- `app.py`: Streamlit web application.
- `model.pkl`: Pre-trained Logistic Regression pipeline.
- `project_info.json`: Dataset feature information and demo defaults.
- `train_model.py`: Script to retrain and evaluate the model.
- `requirements.txt`: Required Python packages.

## Run
1. Extract this ZIP and open the folder in VS Code or Anaconda Prompt.
2. Install packages:
   `python -m pip install -r requirements.txt`
3. Start the website:
   `python -m streamlit run app.py`
4. Enter the measurements and click Predict.

## Model
- Dataset: Wisconsin Diagnostic Breast Cancer dataset bundled with scikit-learn.
- Algorithm: Logistic Regression.
- Preprocessing: Median imputation and StandardScaler.
- Split: 80% training / 20% testing, stratified.
- Held-out test accuracy in this run: 98.25%.

## Important limitation
This is an educational demonstration only, not a clinical tool. It is trained on a specific historical dataset and may not generalize to real patients, hospitals, devices, or populations. The model score is not a medical risk estimate. Never use this app to diagnose, rule out disease, or make treatment decisions.\n