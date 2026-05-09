"""
model_trainer.py
-----------------
Trains and evaluates 3 classifiers on the student mental health dataset.
Saves the best model (Random Forest) + scaler + encoder to the 'model/' folder.

Run: python model_trainer.py
"""

import os
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

# ── 1. Load data ─────────────────────────────────────────────────────────────
df = pd.read_csv("student_mental_health.csv")
print(f"Dataset shape: {df.shape}")
print(df["mental_health_risk"].value_counts())
print()

# ── 2. Encode target ──────────────────────────────────────────────────────────
le = LabelEncoder()
df["risk_encoded"] = le.fit_transform(df["mental_health_risk"])  # High=0 Low=1 Medium=2

X = df[["study_hours", "sleep_hours", "stress_level", "gpa"]]
y = df["risk_encoded"]

# ── 3. Scale features ─────────────────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── 4. Train / test split ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=42, stratify=y
)

# ── 5. Define models ──────────────────────────────────────────────────────────
models = {
    "Random Forest":     RandomForestClassifier(n_estimators=200, random_state=42),
    "Decision Tree":     DecisionTreeClassifier(max_depth=6, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
}

results = {}
print("=" * 55)
print(f"{'Model':<25} {'CV Acc':>8}  {'Test Acc':>9}")
print("=" * 55)

for name, model in models.items():
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    results[name] = {
        "model":    model,
        "cv_mean":  cv_scores.mean(),
        "cv_std":   cv_scores.std(),
        "test_acc": test_acc,
        "y_pred":   y_pred,
    }
    print(f"{name:<25} {cv_scores.mean():.4f}±{cv_scores.std():.3f}  {test_acc:.4f}")

print("=" * 55)

# ── 6. Best model ─────────────────────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["test_acc"])
best      = results[best_name]
print(f"\n[BEST] Best model: {best_name}  (test acc = {best['test_acc']:.4f})\n")

print("Classification Report:")
print(classification_report(y_test, best["y_pred"], target_names=le.classes_))

print("Confusion Matrix:")
print(confusion_matrix(y_test, best["y_pred"]))

# ── 7. Save artifacts ─────────────────────────────────────────────────────────
os.makedirs("model", exist_ok=True)
joblib.dump(best["model"], "model/best_model.pkl")
joblib.dump(scaler,        "model/scaler.pkl")
joblib.dump(le,            "model/label_encoder.pkl")

# Save evaluation metrics for the Streamlit app to read
metrics = {
    "accuracies": {k: round(v["test_acc"], 4) for k, v in results.items()},
    "best_model": best_name,
    "feature_names": ["study_hours", "sleep_hours", "stress_level", "gpa"],
    "classes": list(le.classes_),
}
if hasattr(best["model"], "feature_importances_"):
    metrics["feature_importances"] = list(best["model"].feature_importances_)

joblib.dump(metrics, "model/metrics.pkl")

# Save confusion matrix
cm = confusion_matrix(y_test, best["y_pred"])
np.save("model/confusion_matrix.npy", cm)

print("\n[DONE] Model, scaler, encoder, and metrics saved to model/")
