# 💳 Credit Score Predictor — End-to-End ML Project

A beginner-friendly, production-style machine learning project that predicts a customer's **Credit Score** (High / Average / Low) based on personal and financial features.

---

## 📁 Project Structure

```
creditscoringmodel/
│── dataset.csv          ← Raw dataset (Credit Score Classification)
│── eda.py               ← Step 1: Exploratory Data Analysis
│── preprocess.py        ← Step 2: Data cleaning & feature engineering
│── train_model.py       ← Step 3: Train & compare 4 ML models
│── evaluate.py          ← Step 4: Detailed evaluation & plots
│── app.py               ← Step 5: Streamlit web app
│── best_model.pkl       ← Saved best model (auto-generated)
│── requirements.txt     ← Python dependencies
│── README.md            ← This file
│
└── outputs/
    ├── eda/             ← EDA charts
    ├── pipeline/        ← Scaler, encoders (auto-generated)
    ├── models/          ← All 4 trained models (auto-generated)
    └── evaluation/      ← Confusion matrices, ROC curves (auto-generated)
```

---

## 🚀 How to Run (Step by Step)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run EDA
```bash
python3 eda.py
```
→ Prints dataset info, detects missing values & class imbalance, saves charts to `outputs/eda/`

### 3. Run preprocessing (optional — auto-called by train_model.py)
```bash
python3 preprocess.py
```

### 4. Train all models
```bash
python3 train_model.py
```
→ Trains 4 models, prints comparison table, saves `best_model.pkl`

### 5. Evaluate models in detail
```bash
python3 evaluate.py
```
→ Prints classification reports, confusion matrices, ROC curves

### 6. Launch the web app
```bash
streamlit run app.py
```
→ Opens a browser at `http://localhost:8501`

---

## 📊 Dataset Summary

| Property            | Value                          |
|---------------------|--------------------------------|
| Rows (raw)          | 164                            |
| Rows (after dedup)  | 102                            |
| Features            | 7                              |
| Target              | `Credit Score` (High/Avg/Low)  |
| Missing values      | None                           |
| Duplicate rows      | 62 (removed)                   |
| Class distribution  | High: 69%, Average: 22%, Low: 9% |

---

## 🔢 Features Used

| Feature             | Type        | Encoding              |
|---------------------|-------------|-----------------------|
| Age                 | Numerical   | StandardScaler        |
| Income              | Numerical   | StandardScaler        |
| Number of Children  | Numerical   | StandardScaler        |
| Gender              | Binary cat. | Male=1, Female=0      |
| Education           | Ordinal cat.| HS=0 … Doctorate=4   |
| Marital Status      | Binary cat. | Married=1, Single=0   |
| Home Ownership      | Binary cat. | Owned=1, Rented=0     |

---

## 🤖 Models Trained

| Model               | Strategy for Imbalance         |
|---------------------|-------------------------------|
| Logistic Regression | `class_weight="balanced"`      |
| Decision Tree       | `class_weight="balanced"`      |
| Random Forest       | `class_weight="balanced"`      |
| XGBoost             | SMOTE on training set          |

**Best model** is selected automatically based on:
> **Combined Score = (ROC-AUC + F1-Score) / 2**

---

## ⚙️ Preprocessing Decisions

1. **Duplicate removal** — 62 duplicates removed to avoid data leakage
2. **Ordinal encoding for Education** — natural academic order (HS < Associate < Bachelor < Master < PhD)
3. **Binary encoding for Gender, Marital Status, Home Ownership** — straightforward 0/1
4. **StandardScaler** — ensures no single numerical feature dominates due to scale differences
5. **SMOTE** — applied only to the training set to balance the minority classes without leaking test data
6. **Stratified split** — preserves class ratios in both train and test sets

---

## 📱 Streamlit App Features

- 🎛️ Input sliders/dropdowns for all 7 features
- 🔮 Instant prediction: **High / Average / Low Credit Score**
- 📊 Probability confidence bars for all 3 classes
- 🎨 Dark-mode premium UI with colour-coded results
- ⚡ Cached model loading for fast repeated predictions

---

## 📈 Interpreting Results

| Credit Score | Meaning                            | Action              |
|--------------|------------------------------------|---------------------|
| **High**     | Good credit risk, low default risk | Approve loan        |
| **Average**  | Moderate risk, borderline          | Review carefully    |
| **Low**      | High default risk                  | Reject or add terms |

---

## ⚠️ Disclaimer

This project is for **educational purposes only**. Do not use predictions for real financial decisions. Real-world credit scoring requires additional regulatory compliance, fairness audits, and far more data.

---

*Built with ❤️ using Python · scikit-learn · XGBoost · Streamlit*
