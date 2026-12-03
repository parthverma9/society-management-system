"""
Trains a model that predicts whether a resident will pay maintenance late.

Run from the main project folder (venv active):
    python train_predictor.py

IMPORTANT: this uses SYNTHETIC (made-up) data, because real payment records are
private. The model learns the patterns we put into the generator, so the scores
show that the pipeline works, not how it would perform on a real society.
Say this clearly in your README.
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "months_as_resident",
    "avg_delay_days",
    "late_in_last_3",
    "is_tenant",
    "amount",
    "has_autopay",
]

# ---------- 1. Make the synthetic dataset ----------
rng = np.random.default_rng(42)
N = 1500

months = rng.integers(1, 121, N)
avg_delay = np.round(rng.gamma(1.5, 2.5, N), 1)
late_prob = np.clip(avg_delay / 12, 0.02, 0.9)
late_last_3 = rng.binomial(3, late_prob)
is_tenant = rng.binomial(1, 0.35, N)
amount = rng.choice([2500, 3200, 4000], N)
autopay = rng.binomial(1, 0.3, N)

logit = (
    -2.0
    + 0.15 * avg_delay
    + 0.7 * late_last_3
    + 0.5 * is_tenant
    - 1.0 * autopay
    - 0.006 * months
    + 0.0003 * (amount - 3000)
    + rng.normal(0, 0.5, N)  # real life is noisy
)
paid_late = (rng.random(N) < 1 / (1 + np.exp(-logit))).astype(int)

df = pd.DataFrame({
    "months_as_resident": months,
    "avg_delay_days": avg_delay,
    "late_in_last_3": late_last_3,
    "is_tenant": is_tenant,
    "amount": amount,
    "has_autopay": autopay,
    "paid_late": paid_late,
})
os.makedirs("data", exist_ok=True)
df.to_csv("data/payments_synthetic.csv", index=False)
print(f"Created {len(df)} rows. Share of late payers: {df['paid_late'].mean():.0%}\n")

# ---------- 2. Split into training and test data ----------
X, y = df[FEATURES], df["paid_late"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------- 3. Compare models ----------
candidates = {
    "Baseline (always 'on time')": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
}

results = {}
print(f"{'Model':30}{'Accuracy':>10}{'Precision':>11}{'Recall':>8}{'F1':>7}{'AUC':>7}")
print("-" * 73)
for name, model in candidates.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    results[name] = (auc, model)
    print(
        f"{name:30}{accuracy_score(y_test, pred):>10.2f}"
        f"{precision_score(y_test, pred, zero_division=0):>11.2f}"
        f"{recall_score(y_test, pred):>8.2f}{f1_score(y_test, pred):>7.2f}{auc:>7.2f}"
    )

# ---------- 4. Save the best real model (by AUC) ----------
real = {k: v for k, v in results.items() if not k.startswith("Baseline")}
best_name = max(real, key=lambda k: real[k][0])
best_model = real[best_name][1]

os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/late_payment.joblib")
print(f"\nSaved the best model ({best_name}) to models/late_payment.joblib")

# ---------- 5. Which factors matter most? ----------
if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
else:
    importances = np.abs(best_model[-1].coef_[0])
print("\nMost important factors:")
for feature, score in sorted(zip(FEATURES, importances), key=lambda p: -p[1]):
    print(f"  {feature:22} {score:.2f}")