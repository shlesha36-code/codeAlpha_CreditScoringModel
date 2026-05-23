"""
preprocess.py — Phase 2: Data Preprocessing Pipeline
======================================================
Handles all data cleaning and feature engineering steps.

Steps:
  1. Auto-detect target and feature columns
  2. Remove duplicates
  3. Handle missing values (median for numerical, mode for categorical)
  4. Detect & cap outliers (IQR method)
  5. Encode categorical features
  6. Scale numerical features
  7. Stratified train/test split
  8. Apply SMOTE if class imbalance is detected

Can be run standalone or imported by train_model.py / evaluate.py.

Usage:
    python3 preprocess.py
"""

import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection  import train_test_split
from sklearn.preprocessing    import StandardScaler, LabelEncoder
from imblearn.over_sampling   import SMOTE

# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────
DATASET_PATH  = "dataset.csv"
PIPELINE_DIR  = "outputs/pipeline"
RANDOM_STATE  = 42
TEST_SIZE     = 0.20
os.makedirs(PIPELINE_DIR, exist_ok=True)

# ── Label mappings ────────────────────────────────────────────────────────────
# Map original dataset labels → human-readable creditworthiness labels
LABEL_MAP = {"High": "Good", "Average": "Standard", "Low": "Poor"}

# Ordinal encoding for Education (HS < Assoc < Bach < Masters < PhD)
EDUCATION_ORDER = {
    "High School Diploma": 0,
    "Associate's Degree" : 1,
    "Bachelor's Degree"  : 2,
    "Master's Degree"    : 3,
    "Doctorate"          : 4,
}


# ──────────────────────────────────────────────────────────────────────────────
# AUTO-DETECT TARGET COLUMN
# ──────────────────────────────────────────────────────────────────────────────
def detect_target(df: pd.DataFrame) -> str:
    """Return the most likely target column by scanning column names."""
    keywords = ["credit", "score", "risk", "default", "worth", "class", "label", "target"]
    for col in df.columns:
        if any(k in col.lower() for k in keywords):
            return col
    return df.columns[-1]   # fallback: last column


# ──────────────────────────────────────────────────────────────────────────────
# MAIN PREPROCESSING FUNCTION
# ──────────────────────────────────────────────────────────────────────────────
def get_preprocessed_data(verbose: bool = True):
    """
    Load, clean, encode, scale, and split the dataset.

    Returns
    -------
    X_train, X_test : numpy arrays (ready for model training)
    y_train, y_test : numpy arrays (encoded target labels)
    feature_names   : list of feature column names
    label_encoder   : fitted LabelEncoder for decoding predictions
    """

    # ── 1. Load ───────────────────────────────────────────────────────────────
    df = pd.read_csv(DATASET_PATH)
    TARGET_COL = detect_target(df)
    if verbose:
        print(f"[1/8] Loaded  → {df.shape[0]} rows × {df.shape[1]} cols | Target: '{TARGET_COL}'")

    # Remap target labels to Good / Standard / Poor
    if df[TARGET_COL].isin(LABEL_MAP.keys()).all():
        df[TARGET_COL] = df[TARGET_COL].map(LABEL_MAP)

    # ── 2. Remove duplicates ─────────────────────────────────────────────────
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(df)
    if verbose:
        print(f"[2/8] Duplicates removed  → {removed}  ({len(df)} rows remain)")

    # ── 3. Handle missing values ─────────────────────────────────────────────
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    if TARGET_COL in cat_cols:
        cat_cols.remove(TARGET_COL)

    for col in num_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)   # median is robust to outliers

    for col in cat_cols:
        if df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)  # most frequent category

    if verbose:
        print(f"[3/8] Missing values imputed  → 0 remaining")

    # ── 4. Cap outliers (IQR method, only on numerical features) ─────────────
    for col in num_cols:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR    = Q3 - Q1
        lower  = Q1 - 1.5 * IQR
        upper  = Q3 + 1.5 * IQR
        df[col] = df[col].clip(lower=lower, upper=upper)   # replace extreme values with bounds

    if verbose:
        print(f"[4/8] Outliers capped (IQR)  → {num_cols}")

    # ── 5. Encode categorical features ───────────────────────────────────────
    encoded_parts = []

    # Education → ordinal encoding (order matters academically)
    if "Education" in df.columns:
        df["Education_enc"] = df["Education"].map(EDUCATION_ORDER).fillna(2)
        encoded_parts.append("Education_enc")

    # Binary categorical columns → 0/1 mapping
    binary_mappings = {
        "Gender"        : ("Male", "Male", "Female"),    # col, value=1, value=0
        "Marital Status": ("Married", "Married", "Single"),
        "Home Ownership": ("Owned", "Owned", "Rented"),
    }
    for col, (_, val_one, _) in binary_mappings.items():
        if col in df.columns:
            new_col = col.replace(" ", "") + "_enc"
            df[new_col] = (df[col] == val_one).astype(int)
            encoded_parts.append(new_col)

    if verbose:
        print(f"[5/8] Categorical encoding done  → {encoded_parts}")

    # ── 6. Build feature matrix ───────────────────────────────────────────────
    # Collect numerical + encoded columns
    feature_names = num_cols.copy()
    for col in encoded_parts:
        if col not in feature_names:
            feature_names.append(col)

    X = df[feature_names].values

    # ── 7. Encode target column ───────────────────────────────────────────────
    # LabelEncoder: alphabetical → Good=0, Poor=1, Standard=2
    # We'll use inverse_transform later to recover human-readable labels
    le = LabelEncoder()
    y  = le.fit_transform(df[TARGET_COL])
    if verbose:
        print(f"[6/8] Target encoded  → {dict(enumerate(le.classes_))}")

    # ── 8. Scale features ──────────────────────────────────────────────────────
    scaler = StandardScaler()
    X      = scaler.fit_transform(X)

    # Save preprocessing artifacts so app.py can use them
    joblib.dump(scaler,          f"{PIPELINE_DIR}/scaler.pkl")
    joblib.dump(le,              f"{PIPELINE_DIR}/label_encoder.pkl")
    joblib.dump(feature_names,   f"{PIPELINE_DIR}/feature_names.pkl")
    joblib.dump(EDUCATION_ORDER, f"{PIPELINE_DIR}/education_order.pkl")
    if verbose:
        print(f"[7/8] Artifacts saved  → '{PIPELINE_DIR}/'")

    # ── 9. Stratified train/test split ────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    if verbose:
        unique, cnts = np.unique(y_train, return_counts=True)
        print(f"[8/8] Split  → Train: {len(X_train)}  |  Test: {len(X_test)}")
        print(f"       Train class dist: {dict(zip(le.classes_[unique], cnts))}")

    # ── 10. SMOTE — only if imbalance exists in training set ──────────────────
    unique, counts = np.unique(y_train, return_counts=True)
    imbalance_ratio = counts.max() / counts.min()
    if imbalance_ratio > 1.5:
        k = min(3, counts.min() - 1)   # k_neighbors must be < minority class size
        if k >= 1:
            sm = SMOTE(random_state=RANDOM_STATE, k_neighbors=k)
            X_train, y_train = sm.fit_resample(X_train, y_train)
            u2, c2 = np.unique(y_train, return_counts=True)
            if verbose:
                print(f"       SMOTE applied  → {dict(zip(le.classes_[u2], c2))}")
        else:
            if verbose:
                print("       SMOTE skipped (too few minority samples).")
    else:
        if verbose:
            print("       Classes balanced — SMOTE not needed.")

    return X_train, X_test, y_train, y_test, feature_names, le


# ──────────────────────────────────────────────────────────────────────────────
# RUN STANDALONE
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  PHASE 2 — PREPROCESSING PIPELINE")
    print("=" * 60 + "\n")
    X_train, X_test, y_train, y_test, feats, le = get_preprocessed_data()
    print("\n✅  Preprocessing complete!")
    print(f"   X_train : {X_train.shape}")
    print(f"   X_test  : {X_test.shape}")
    print(f"   Features: {feats}")
    print(f"   Classes : {list(le.classes_)}\n")
