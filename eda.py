"""
eda.py — Phase 1: Exploratory Data Analysis
=============================================
Run this FIRST to understand the dataset before building models.

What this script does:
  1. Loads and inspects the dataset
  2. Reports shape, dtypes, missing values, duplicates
  3. Analyzes target class distribution
  4. Detects outliers in numerical columns
  5. Generates and saves multiple visualizations

Usage:
    python3 eda.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")           # work without a screen/display
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
DATASET_PATH = "dataset.csv"
OUTPUT_DIR   = "outputs/eda"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Colour palette used throughout
PALETTE = ["#4ade80", "#facc15", "#f87171"]    # Green / Yellow / Red  (Good/Standard/Poor)
sns.set_theme(style="darkgrid", palette="muted")

# ──────────────────────────────────────────────────────────────────────────────
# HELPER — detect target column automatically
# ──────────────────────────────────────────────────────────────────────────────
def detect_target(df: pd.DataFrame) -> str:
    """
    Scan column names for credit/risk/score-related keywords
    and return the most likely target column name.
    """
    keywords = ["credit", "score", "risk", "default", "worth", "class", "label", "target"]
    for col in df.columns:
        if any(k in col.lower() for k in keywords):
            return col
    # Fallback: last column
    return df.columns[-1]


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load Dataset
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("   PHASE 1 — EXPLORATORY DATA ANALYSIS")
print("=" * 65)

df = pd.read_csv(DATASET_PATH)
print(f"\n✅ Dataset loaded  →  {df.shape[0]:,} rows  ×  {df.shape[1]} columns")

TARGET_COL = detect_target(df)
print(f"🎯 Target column detected  →  '{TARGET_COL}'")

# Map existing labels to richer credit labels if they match High/Average/Low
LABEL_MAP = {"High": "Good", "Average": "Standard", "Low": "Poor"}
if df[TARGET_COL].isin(LABEL_MAP.keys()).all():
    df[TARGET_COL] = df[TARGET_COL].map(LABEL_MAP)
    print(f"   Labels remapped  →  Good / Standard / Poor")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 2 — Basic Info
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("📋  COLUMN NAMES & DATA TYPES")
print("─" * 65)
print(df.dtypes.to_string())

print("\n📊  STATISTICAL SUMMARY")
print(df.describe(include="all").to_string())

# ──────────────────────────────────────────────────────────────────────────────
# STEP 3 — Missing Values
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("🔍  MISSING VALUES REPORT")
print("─" * 65)
missing_count = df.isnull().sum()
missing_pct   = (missing_count / len(df) * 100).round(2)
missing_df    = pd.DataFrame({"Count": missing_count, "Percent (%)": missing_pct})
missing_any   = missing_df[missing_df["Count"] > 0]
if missing_any.empty:
    print("✅  No missing values found!")
else:
    print(missing_any.to_string())

# ──────────────────────────────────────────────────────────────────────────────
# STEP 4 — Duplicates
# ──────────────────────────────────────────────────────────────────────────────
dup_count = df.duplicated().sum()
print(f"\n♻️   DUPLICATE ROWS  →  {dup_count}")
if dup_count:
    print(f"     → Will be removed during preprocessing.")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 5 — Column type detection
# ──────────────────────────────────────────────────────────────────────────────
numerical_cols   = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
if TARGET_COL in categorical_cols:
    categorical_cols.remove(TARGET_COL)

print(f"\n🔢  NUMERICAL COLUMNS    : {numerical_cols}")
print(f"📝  CATEGORICAL COLUMNS  : {categorical_cols}")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 6 — Outlier Detection (IQR method)
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("📌  OUTLIER DETECTION  (IQR method)")
print("─" * 65)
for col in numerical_cols:
    Q1, Q3  = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR     = Q3 - Q1
    outliers = ((df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)).sum()
    print(f"  {col:25s}  →  {outliers} outlier(s)")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 7 — Target Distribution
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print(f"🎯  TARGET DISTRIBUTION  →  '{TARGET_COL}'")
print("─" * 65)
ordered = ["Good", "Standard", "Poor"]
present = [c for c in ordered if c in df[TARGET_COL].unique()]
counts  = df[TARGET_COL].value_counts().reindex(present)
pcts    = (counts / counts.sum() * 100).round(2)
dist_df = pd.DataFrame({"Count": counts, "Percent (%)": pcts})
print(dist_df.to_string())

majority_pct = pcts.max()
if majority_pct > 60:
    print(f"\n⚠️   CLASS IMBALANCE detected  →  '{pcts.idxmax()}' = {majority_pct}%")
    print("    → SMOTE / class_weight will be applied during training.")
else:
    print(f"\n✅  Classes are reasonably balanced.")

# ──────────────────────────────────────────────────────────────────────────────
# STEP 8 — VISUALIZATIONS
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("🎨  GENERATING VISUALIZATIONS ...")
print("─" * 65)

color_map = {"Good": "#4ade80", "Standard": "#facc15", "Poor": "#f87171"}

# ── 8a. Target Distribution ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(counts.index, counts.values,
              color=[color_map.get(c, "#60a5fa") for c in counts.index],
              edgecolor="white", width=0.5)
ax.set_title("Credit Score Class Distribution", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Credit Score Category", fontsize=11)
ax.set_ylabel("Number of Customers", fontsize=11)
for bar, pct in zip(bars, pcts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
            f"{pct:.1f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
plt.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/01_target_distribution.png", dpi=150)
plt.close()
print(f"  💾  01_target_distribution.png")

# ── 8b. Numerical Distributions by Target ─────────────────────────────────
if numerical_cols:
    fig, axes = plt.subplots(1, len(numerical_cols),
                             figsize=(5 * len(numerical_cols), 4))
    if len(numerical_cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, numerical_cols):
        for label in present:
            subset = df[df[TARGET_COL] == label][col]
            ax.hist(subset, bins=14, alpha=0.65, label=label,
                    color=color_map.get(label, "#60a5fa"), edgecolor="white")
        ax.set_title(f"{col}", fontsize=12, fontweight="bold")
        ax.set_xlabel(col, fontsize=10)
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=8)
    fig.suptitle("Numerical Feature Distributions by Credit Score",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/02_numerical_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾  02_numerical_distributions.png")

# ── 8c. Box plots (outlier visual) ────────────────────────────────────────
if numerical_cols:
    fig, axes = plt.subplots(1, len(numerical_cols),
                             figsize=(5 * len(numerical_cols), 4))
    if len(numerical_cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, numerical_cols):
        data_by_class = [df[df[TARGET_COL] == lbl][col].dropna().values for lbl in present]
        bp = ax.boxplot(data_by_class, patch_artist=True, notch=False,
                        labels=present, widths=0.5)
        for patch, lbl in zip(bp["boxes"], present):
            patch.set_facecolor(color_map.get(lbl, "#60a5fa"))
            patch.set_alpha(0.7)
        ax.set_title(f"{col} — Box Plot", fontsize=11, fontweight="bold")
        ax.set_ylabel(col)
    plt.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/03_boxplots.png", dpi=150)
    plt.close()
    print(f"  💾  03_boxplots.png")

# ── 8d. Categorical Count Plots ───────────────────────────────────────────
if categorical_cols:
    ncols = min(2, len(categorical_cols))
    nrows = (len(categorical_cols) + 1) // 2
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(6 * ncols, 4 * nrows))
    axes = np.array(axes).flatten()
    for i, col in enumerate(categorical_cols):
        ct = pd.crosstab(df[col], df[TARGET_COL])[present]
        ct.plot(kind="bar", ax=axes[i],
                color=[color_map[c] for c in present],
                edgecolor="white", width=0.65)
        axes[i].set_title(f"{col} vs Credit Score", fontsize=11, fontweight="bold")
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Count")
        axes[i].set_xticklabels(axes[i].get_xticklabels(), rotation=30, ha="right")
        axes[i].legend(title="Credit Score", fontsize=8)
    # Hide any extra subplots
    for j in range(len(categorical_cols), len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/04_categorical_vs_target.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾  04_categorical_vs_target.png")

# ── 8e. Correlation Heatmap ───────────────────────────────────────────────
score_map = {"Good": 2, "Standard": 1, "Poor": 0}
df_corr   = df[numerical_cols].copy()
df_corr["Credit_Score_num"] = df[TARGET_COL].map(score_map)
fig, ax = plt.subplots(figsize=(max(5, len(df_corr.columns)), max(4, len(df_corr.columns) - 1)))
sns.heatmap(df_corr.corr(), annot=True, fmt=".2f", cmap="RdYlGn",
            linewidths=0.5, ax=ax, square=True, vmin=-1, vmax=1)
ax.set_title("Correlation Heatmap", fontsize=13, fontweight="bold", pad=10)
plt.tight_layout()
fig.savefig(f"{OUTPUT_DIR}/05_correlation_heatmap.png", dpi=150)
plt.close()
print(f"  💾  05_correlation_heatmap.png")

# ── 8f. Income vs Target violin ───────────────────────────────────────────
if "Income" in df.columns:
    fig, ax = plt.subplots(figsize=(7, 4))
    parts = ax.violinplot(
        [df[df[TARGET_COL] == lbl]["Income"].dropna().values for lbl in present],
        positions=range(len(present)), showmedians=True
    )
    for pc, lbl in zip(parts["bodies"], present):
        pc.set_facecolor(color_map.get(lbl, "#60a5fa"))
        pc.set_alpha(0.7)
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels(present)
    ax.set_title("Income Distribution by Credit Score", fontsize=13, fontweight="bold")
    ax.set_ylabel("Income")
    ax.set_xlabel("Credit Score Category")
    plt.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/06_income_by_credit.png", dpi=150)
    plt.close()
    print(f"  💾  06_income_by_credit.png")

# Save EDA dataset summary to CSV for reference
summary = pd.DataFrame({
    "Column"       : df.columns.tolist(),
    "DType"        : df.dtypes.astype(str).tolist(),
    "Missing"      : df.isnull().sum().tolist(),
    "Unique Values": df.nunique().tolist(),
})
summary.to_csv(f"{OUTPUT_DIR}/eda_column_summary.csv", index=False)
print(f"  💾  eda_column_summary.csv")

print(f"\n✅  EDA complete!  →  All outputs saved in '{OUTPUT_DIR}/'")
print("    Next step: python3 preprocess.py\n")
