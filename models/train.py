"""
BioDapt — Model Training Pipeline
===================================
Models trained:
  1. Multi-label Random Forest Classifier → application type prediction
  2. Gradient Boosting Regressor          → biodegradation time prediction

Run:
    python models/train.py

Output:
    models/classifier.pkl
    models/regressor.pkl
    models/training_report.txt
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (f1_score, classification_report,
                             r2_score, mean_absolute_error)
from sklearn.preprocessing import LabelEncoder

# ─────────────────────────────────────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────────────────────────────────────
base = os.path.dirname(os.path.dirname(__file__))
df   = pd.read_csv(os.path.join(base, "data", "processed", "cleaned_materials.csv"))

FEATURES  = ["tensile", "elongation", "wvp", "cost", "temp_resist"]
LABEL_COLS = ["app_food", "app_pharma", "app_ecommerce", "app_industrial"]
TARGET_REG = "biodeg_compost"

# Encode disposal condition as numeric feature for regressor
le = LabelEncoder()
df["disposal_enc"] = le.fit_transform(df["disposal_condition"])

REG_FEATURES = FEATURES + ["disposal_enc"]

X      = df[FEATURES]
X_reg  = df[REG_FEATURES]
y_clf  = df[LABEL_COLS]
y_reg  = df[TARGET_REG]

# ─────────────────────────────────────────────────────────────────────────────
# Train / test split
# ─────────────────────────────────────────────────────────────────────────────
X_tr, X_te, yc_tr, yc_te = train_test_split(
    X, y_clf, test_size=0.25, random_state=42
)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
    X_reg, y_reg, test_size=0.25, random_state=42
)

# ─────────────────────────────────────────────────────────────────────────────
# Model 1 — Multi-label Classifier
# ─────────────────────────────────────────────────────────────────────────────
print("\nTraining classifier...")
clf = MultiOutputClassifier(
    RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
)
clf.fit(X_tr, yc_tr)
yc_pred = clf.predict(X_te)

f1_macro  = f1_score(yc_te, yc_pred, average="macro",  zero_division=0)
f1_micro  = f1_score(yc_te, yc_pred, average="micro",  zero_division=0)
f1_sample = f1_score(yc_te, yc_pred, average="samples", zero_division=0)

print(f"  F1 macro  : {f1_macro:.4f}")
print(f"  F1 micro  : {f1_micro:.4f}")
print(f"  F1 samples: {f1_sample:.4f}")

# Per-label breakdown
print("\n  Per-label performance:")
for i, label in enumerate(LABEL_COLS):
    from sklearn.metrics import f1_score as f1s
    lf1 = f1s(yc_te.iloc[:, i], yc_pred[:, i], zero_division=0)
    print(f"    {label:<20}: F1 = {lf1:.3f}")

# Feature importance (average across all estimators)
importances = np.mean(
    [est.feature_importances_ for est in clf.estimators_], axis=0
)
feat_imp = pd.Series(importances, index=FEATURES).sort_values(ascending=False)
print("\n  Feature importances (classifier):")
for feat, imp in feat_imp.items():
    bar = "█" * int(imp * 40)
    print(f"    {feat:<12}: {bar} {imp:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# Model 2 — Biodegradation Regressor
# ─────────────────────────────────────────────────────────────────────────────
print("\nTraining regressor...")
reg = GradientBoostingRegressor(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.08,
    min_samples_leaf=3,
    subsample=0.85,
    random_state=42
)
reg.fit(Xr_tr, yr_tr)
yr_pred = reg.predict(Xr_te)

r2  = r2_score(yr_te, yr_pred)
mae = mean_absolute_error(yr_te, yr_pred)
print(f"  R² Score : {r2:.4f}")
print(f"  MAE      : {mae:.2f} days")

# Cross-validated R²
cv_scores = cross_val_score(reg, X_reg, y_reg, cv=5, scoring="r2")
print(f"  CV R²    : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

print("\n  Feature importances (regressor):")
reg_imp = pd.Series(reg.feature_importances_, index=REG_FEATURES).sort_values(ascending=False)
for feat, imp in reg_imp.items():
    bar = "█" * int(imp * 40)
    print(f"    {feat:<14}: {bar} {imp:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# Save models + label encoder
# ─────────────────────────────────────────────────────────────────────────────
os.makedirs(os.path.join(base, "models"), exist_ok=True)

with open(os.path.join(base, "models", "classifier.pkl"),    "wb") as f: pickle.dump(clf, f)
with open(os.path.join(base, "models", "regressor.pkl"),     "wb") as f: pickle.dump(reg, f)
with open(os.path.join(base, "models", "label_encoder.pkl"), "wb") as f: pickle.dump(le, f)

# ─────────────────────────────────────────────────────────────────────────────
# Save training report
# ─────────────────────────────────────────────────────────────────────────────
report = f"""BioDapt — Model Training Report
=================================
Dataset      : {len(df)} rows, {df['material_name'].nunique()} materials
Train/Test   : 75% / 25%

CLASSIFIER (Multi-label Random Forest)
  F1 macro   : {f1_macro:.4f}
  F1 micro   : {f1_micro:.4f}
  F1 samples : {f1_sample:.4f}

REGRESSOR (Gradient Boosting — biodegradation time)
  R² Score   : {r2:.4f}
  MAE        : {mae:.2f} days
  CV R² (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}

Files saved:
  models/classifier.pkl
  models/regressor.pkl
  models/label_encoder.pkl
"""

with open(os.path.join(base, "models", "training_report.txt"), "w") as f:
    f.write(report)

print(f"\n{'='*45}")
print("  Training complete. Models saved.")
print(f"{'='*45}")
print(f"\n  Next step: streamlit run app/main.py")
