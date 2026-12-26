
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


def train_model(expression):

    print("Preparing machine learning dataset...")

    samples = expression.columns

    labels = []
    patient_ids = []

    for sample in samples:
        parts = sample.split("-")

        labels.append(1 if parts[3][:2] == "01" else 0)
        patient_ids.append("-".join(parts[:3]))

    X = expression.T
    y = np.array(labels)
    groups = np.array(patient_ids)

    print("Samples:", len(X))
    print("Genes:", X.shape[1])
    print("Tumour:", sum(y == 1))
    print("Normal:", sum(y == 0))

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ])

    print("\nTraining Logistic Regression...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y_test, probabilities)
    }

    print("\nMODEL PERFORMANCE")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Normal", "Tumour"],
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # Save trained model
    project_dir = Path(__file__).resolve().parents[1]
    model_dir = project_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "breast_cancer_model.pkl"
    joblib.dump(model, model_path)

    print("\nModel saved successfully!")
    print("Location:", model_path)

    return model, metrics


if __name__ == "__main__":

    from data_loader import load_expression_data
    from preprocessing import preprocess_expression

    raw_data = load_expression_data()
    processed_data = preprocess_expression(raw_data)

    train_model(processed_data)
