import json
import pickle

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Define models
models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=3000))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=200, random_state=42
        ))
    ]),

    "SVM": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", SVC(probability=True, random_state=42))
    ])
}

results = {}
trained_models = {}

# Train and evaluate
for name, model in models.items():

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    # Malignant is class 0
    malignant_scores = probabilities[:, 0]
    malignant_actual = (y_test == 0).astype(int)
    malignant_predicted = (predictions == 0).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(
            malignant_actual, malignant_predicted, zero_division=0
        )),
        "recall": float(recall_score(
            malignant_actual, malignant_predicted, zero_division=0
        )),
        "f1_score": float(f1_score(
            malignant_actual, malignant_predicted, zero_division=0
        )),
        "roc_auc": float(roc_auc_score(
            malignant_actual, malignant_scores
        ))
    }

    results[name] = metrics
    trained_models[name] = model

    print("\n", name)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

# Save Logistic Regression model for existing app
selected_model = trained_models["Logistic Regression"]

with open("model.pkl", "wb") as file:
    pickle.dump(selected_model, file)

# Create project information
info = {
    "accuracy": results["Logistic Regression"]["accuracy"],
    "metrics": results["Logistic Regression"],
    "model_comparison": results,
    "features": data.feature_names.tolist(),
    "target_names": data.target_names.tolist(),
    "medians": X_train.mean(axis=0).tolist(),
    "minimums": X.min(axis=0).tolist(),
    "maximums": X.max(axis=0).tolist()
}

# Save JSON
with open("project_info.json", "w") as file:
    json.dump(info, file, indent=4)

print("\nModel saved successfully!")
print("Project information updated!")