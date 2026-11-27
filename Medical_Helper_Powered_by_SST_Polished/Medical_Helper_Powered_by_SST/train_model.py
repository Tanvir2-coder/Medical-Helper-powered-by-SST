"""
Train and save the Medical Helper classification models.
Dataset: scikit-learn Wisconsin Diagnostic Breast Cancer dataset.
Run: python train_model.py
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve
)

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

def main():
    dataset = load_breast_cancer()
    X = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    # sklearn's original target: 0=malignant, 1=benign.
    # Re-map to 1=malignant and 0=benign for intuitive positive-class metrics.
    y = pd.Series((dataset.target == 0).astype(int), name="diagnosis")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42))
        ]),
        "KNN": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5, weights="distance"))
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=400, min_samples_leaf=2, class_weight="balanced",
                random_state=42, n_jobs=-1
            ))
        ]),
    }
    models["Soft Voting Ensemble"] = VotingClassifier(
        estimators=[
            ("logistic", models["Logistic Regression"]),
            ("knn", models["KNN"]),
            ("random_forest", models["Random Forest"]),
        ],
        voting="soft",
        weights=[1, 1, 2],
        n_jobs=-1
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    fitted = {}
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=None)
        model.fit(X_train, y_train)
        fitted[name] = model
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        rows.append({
            "model": name,
            "cv_auc_mean": float(scores.mean()),
            "cv_auc_std": float(scores.std()),
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, prob)),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            "classification_report": classification_report(
                y_test, pred, target_names=["Benign", "Malignant"],
                output_dict=True, zero_division=0
            ),
            "roc_curve": {
                "fpr": roc_curve(y_test, prob)[0].tolist(),
                "tpr": roc_curve(y_test, prob)[1].tolist()
            }
        })

    results = pd.DataFrame(rows).sort_values("cv_auc_mean", ascending=False)
    best_model_name = str(results.iloc[0]["model"])

    # Save a compact bundle with models, schema, training split and evaluation.
    bundle = {
        "models": fitted,
        "feature_names": list(X.columns),
        "best_model_name": best_model_name,
        "results": results.to_dict(orient="records"),
        "positive_class": "Malignant",
        "class_mapping": {"0": "Benign", "1": "Malignant"},
        "dataset_description": "Wisconsin Diagnostic Breast Cancer dataset (569 samples, 30 numeric features)"
    }
    joblib.dump(bundle, ARTIFACTS / "medical_helper_models.joblib")
    results.drop(columns=["confusion_matrix", "classification_report", "roc_curve"]).to_csv(
        ARTIFACTS / "model_metrics.csv", index=False
    )
    X_test.assign(actual_diagnosis=y_test.values).to_csv(ARTIFACTS / "heldout_test_data.csv", index=False)

    print("\nTraining completed successfully.")
    print(f"Best model by mean 5-fold CV ROC-AUC: {best_model_name}")
    print(results[["model", "cv_auc_mean", "cv_auc_std", "accuracy", "precision", "recall", "f1", "roc_auc"]].to_string(index=False))
    print(f"\nSaved model bundle: {ARTIFACTS / 'medical_helper_models.joblib'}")

if __name__ == "__main__":
    main()
