"""
generate_dataset.py
--------------------
Generates a synthetic but realistic Student Mental Health dataset (~500 rows).
Run this ONCE before training: python generate_dataset.py
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 500

study_hours = np.random.uniform(1, 12, N)
sleep_hours  = np.random.uniform(3, 10, N)
stress_level = np.random.uniform(1, 10, N)
gpa          = np.random.uniform(4.0, 10.0, N)

# Risk scoring: high stress + low sleep + extreme study hours + low gpa → High risk
risk_score = (
    (stress_level / 10) * 0.40
    + ((10 - sleep_hours) / 10) * 0.30
    + (np.abs(study_hours - 6) / 6) * 0.15   # deviation from healthy 6 hrs
    + ((10 - gpa) / 10) * 0.15
)

# Add a little noise
risk_score += np.random.normal(0, 0.05, N)
risk_score = np.clip(risk_score, 0, 1)


def classify(score):
    if score < 0.35:
        return "Low"
    elif score < 0.60:
        return "Medium"
    else:
        return "High"


mental_health_risk = [classify(s) for s in risk_score]

df = pd.DataFrame({
    "study_hours":       np.round(study_hours, 1),
    "sleep_hours":       np.round(sleep_hours, 1),
    "stress_level":      np.round(stress_level, 1),
    "gpa":               np.round(gpa, 2),
    "mental_health_risk": mental_health_risk
})

df.to_csv("student_mental_health.csv", index=False)
print(f"[OK] Dataset generated: {N} rows")
print(df["mental_health_risk"].value_counts())
print(df.head())
