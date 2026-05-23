"""
train_model.py — Phase 3 & 4: Model Training, Tuning & Evaluation
================================================================
Trains 4 classifiers, performs hyperparameter tuning, and selects the best model.

Models:
  1. Logistic Regression
  2. Decision Tree
  3. Random Forest
  4. XGBoost

Includes GridSearchCV for hyperparameter optimization.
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

from sklearn.linear_model     import LogisticRegression
from sklearn.tree             import DecisionTreeClassifier
from sklearn.ensemble         import RandomForestClassifier
from xgboost                  import XGBClassifier
from sklearn.model_selection  import GridSearchCV

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

from preprocess import get_preprocessed_data

# ─── Config ───────────────────────────────────────────────────────────────────
RANDOM_STATE  = 42
OUTPUT_DIR    = "outputs"
MODEL_DIR     = "outputs/models"
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ─── Define models & Hyperparameter Grids ─────────────────────────────────────
def get_model_configs():
    """Return a list of dicts with model instances and their param grids."""
    return [
        {
            "name": "Logistic Regression",
            "model": LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE, solver='lbfgs'),
            "params": {
                'C': [0.1, 1, 10]
            }
        },
        {
            "name": "Decision Tree",
            "model": DecisionTreeClassifier(class_weight='balanced', random_state=RANDOM_STATE),
            "params": {
                'max_depth': [4, 6, 8, 10],
                'min_samples_split': [2, 5]
            }
        },
        {
            "name": "Random Forest",
            "model": RandomForestClassifier(class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1),
            "params": {
                'n_estimators': [100, 200],
                'max_depth': [6, 10, None]
            }
        },
        {
            "name": "XGBoost",
            "model": XGBClassifier(eval_metric='mlogloss', random_state=RANDOM_STATE, verbosity=0),
            "params": {
                'n_estimators': [100, 200],
                'learning_rate': [0.05, 0.1],
                'max_depth': [3, 5]
            }
        }
    ]


# ─── Evaluate a single model ──────────────────────────────────────────────────
def evaluate_model(model, X_test, y_test):
    """Compute metrics for a fitted model."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    metrics = {
        "Accuracy" : round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "Recall"   : round(recall_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "F1-Score" : round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "ROC-AUC"  : round(roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted"), 4),
    }
    return metrics


# ─── Main training loop ───────────────────────────────────────────────────────
def train_and_tune_models():
    print("=" * 65)
    print("  PHASE 3 & 4 — MODEL TRAINING & HYPERPARAMETER TUNING")
    print("=" * 65)

    # Load preprocessed data
    X_train, X_test, y_train, y_test, feature_names, le = get_preprocessed_data(verbose=False)
    print(f"\n✅ Data ready  → Train: {X_train.shape}  |  Test: {X_test.shape}")

    configs  = get_model_configs()
    results  = {}
    best_models_dict = {}

    for cfg in configs:
        name = cfg["name"]
        print(f"\n🏋️  Tuning & Training: {name} ...")
        
        # GridSearchCV for hyperparameter tuning
        grid_search = GridSearchCV(
            estimator=cfg["model"],
            param_grid=cfg["params"],
            cv=3,
            scoring='f1_weighted',
            n_jobs=-1
        )
        grid_search.fit(X_train, y_train)
        
        best_model = grid_search.best_estimator_
        metrics = evaluate_model(best_model, X_test, y_test)
        results[name] = metrics
        best_models_dict[name] = best_model

        # Save individual model
        safe_name = name.lower().replace(" ", "_")
        joblib.dump(best_model, f"{MODEL_DIR}/{safe_name}.pkl")
        
        print(f"   Best Params: {grid_search.best_params_}")
        print(f"   Accuracy={metrics['Accuracy']:.4f} | F1={metrics['F1-Score']:.4f} | ROC-AUC={metrics['ROC-AUC']:.4f}")

    # ── Comparison table ──────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  MODEL COMPARISON (Ranked by F1-Score)")
    print("=" * 65)
    results_df = pd.DataFrame(results).T
    results_df.index.name = "Model"
    results_df = results_df.sort_values("F1-Score", ascending=False)
    print(results_df.to_string())

    # Save comparison table
    results_df.to_csv(f"{OUTPUT_DIR}/model_comparison.csv")

    # ── Best model selection ──────────────────────────────────────────────
    best_name = results_df.index[0]
    best_model = best_models_dict[best_name]

    print(f"\n🏆 WINNER: {best_name}")
    print(f"   F1-Score: {results_df.loc[best_name, 'F1-Score']:.4f}")
    print(f"   Reason  : This model achieved the highest weighted F1-score on the test set, "
          f"balancing precision and recall effectively across all credit classes.")

    # Save best model
    joblib.dump(best_model, "best_model.pkl")
    print(f"\n💾 Best model saved → best_model.pkl")

    # ── Feature importance chart ──────────────────────────────────────────
    _plot_feature_importance(best_model, best_name, feature_names)

    return best_model, best_name, results_df, X_test, y_test, le


# ─── Feature Importance Plot ──────────────────────────────────────────────────
def _plot_feature_importance(model, model_name, feature_names):
    """Plot importance for the best model."""
    try:
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_).mean(axis=0)
        else:
            return

        idx = np.argsort(importances)
        plt.figure(figsize=(10, 6))
        plt.barh(range(len(idx)), importances[idx], align='center', color='#3498db')
        plt.yticks(range(len(idx)), [feature_names[i] for i in idx])
        plt.xlabel('Importance Score')
        plt.title(f'Feature Importance — {model_name}')
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/feature_importance.png", dpi=150)
        plt.close()
        print(f"💾 Saved: {OUTPUT_DIR}/feature_importance.png")
    except Exception as e:
        print(f"⚠️  Importance plot failed: {e}")


# ─── Run standalone ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    train_and_tune_models()
    print("\n✅ Phase 3 & 4 complete!\n")
