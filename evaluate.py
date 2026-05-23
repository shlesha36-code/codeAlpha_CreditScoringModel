"""
evaluate.py — Phase 4: Model Evaluation
========================================
Generates detailed metrics and visualizations for all trained models.
"""

import numpy as np
import pandas as pd
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score,
    f1_score,
)

from preprocess import get_preprocessed_data

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_DIR  = "outputs/models"
OUTPUT_DIR = "outputs/evaluation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_FILES = {
    "Logistic Regression": f"{MODEL_DIR}/logistic_regression.pkl",
    "Decision Tree"      : f"{MODEL_DIR}/decision_tree.pkl",
    "Random Forest"      : f"{MODEL_DIR}/random_forest.pkl",
    "XGBoost"            : f"{MODEL_DIR}/xgboost.pkl",
}


# ─── Confusion Matrix Plot ────────────────────────────────────────────────────
def plot_confusion_matrix(model, X_test, y_test, class_names, model_name):
    y_pred = model.predict(X_test)
    cm     = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix — {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    safe = model_name.lower().replace(" ", "_")
    plt.savefig(f"{OUTPUT_DIR}/cm_{safe}.png", dpi=150)
    plt.close()


# ─── Full Evaluation ──────────────────────────────────────────────────────────
def evaluate_all():
    print("=" * 65)
    print("  PHASE 4 — DETAILED MODEL EVALUATION")
    print("=" * 65)

    _, X_test, _, y_test, feature_names, le = get_preprocessed_data(verbose=False)
    class_names = list(le.classes_)

    summary_rows = []

    for model_name, model_path in MODEL_FILES.items():
        if not os.path.exists(model_path):
            continue

        print(f"\n📊  Evaluating: {model_name} ...")
        model = joblib.load(model_path)
        
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")
        auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")

        print(f"   Accuracy: {acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")
        print("\n   Classification Report:")
        print(classification_report(y_test, y_pred, target_names=class_names))

        plot_confusion_matrix(model, X_test, y_test, class_names, model_name)

        summary_rows.append({
            "Model": model_name,
            "Accuracy": acc,
            "F1-Score": f1,
            "ROC-AUC": auc
        })

    # Final summary table
    summary_df = pd.DataFrame(summary_rows).sort_values("F1-Score", ascending=False)
    summary_df.to_csv(f"{OUTPUT_DIR}/evaluation_summary.csv", index=False)
    print("\n✅ Evaluation Summary Table Saved.")
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    evaluate_all()
