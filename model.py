"""
model.py — Self-contained credit decision model.

Generates a synthetic consumer-lending dataset with realistic, signed
relationships, trains a logistic-regression probability-of-default model,
and exposes per-applicant top drivers via SHAP. Self-contained by design:
no external data file, no download, runs anywhere in seconds.

The synthetic generator is transparent (the true coefficients are known),
which is itself useful for a model-risk reader: you can check that the
fitted model recovers the relationships the data actually contains.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

FEATURES = [
    "debt_to_income",        # higher -> more risk
    "credit_utilization",    # higher -> more risk
    "delinquencies_2yr",     # higher -> more risk
    "months_employed",       # higher -> less risk
    "annual_income",         # higher -> less risk
]

# Human-readable adverse-action phrasing for each feature.
REASON_PHRASING = {
    "debt_to_income": "High debt-to-income ratio",
    "credit_utilization": "High credit utilization",
    "delinquencies_2yr": "Recent delinquencies",
    "months_employed": "Limited employment history",
    "annual_income": "Income relative to requested amount",
}


def generate_dataset(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dti = rng.beta(2, 5, n) * 0.8
    util = rng.beta(2, 4, n)
    delinq = rng.poisson(0.4, n).clip(0, 6)
    months_emp = rng.gamma(3, 20, n).clip(0, 360)
    income = rng.lognormal(11, 0.5, n).clip(20000, 400000)

    # Known true relationship (standardized contributions -> logit).
    # Coefficients chosen to give a separable-but-noisy problem (AUC ~0.80),
    # matching the German Credit baseline and a realistic lending model.
    z = (
        4.8 * (dti - 0.25)
        + 4.0 * (util - 0.40)
        + 0.95 * delinq
        - 0.010 * (months_emp - 60)
        - 0.000022 * (income - 70000)
        - 1.4
    )
    p_default = 1 / (1 + np.exp(-z))
    default = rng.binomial(1, p_default)

    return pd.DataFrame({
        "debt_to_income": dti,
        "credit_utilization": util,
        "delinquencies_2yr": delinq,
        "months_employed": months_emp,
        "annual_income": income,
        "default": default,
    })


class CreditModel:
    """Logistic-regression PD model with SHAP-based per-decision drivers."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(max_iter=1000)
        self.auc_: float | None = None
        self._explainer = None
        self._background = None

    def fit(self, df: pd.DataFrame) -> "CreditModel":
        X = df[FEATURES].values
        y = df["default"].values
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.25, random_state=self.seed, stratify=y
        )
        Xtr_s = self.scaler.fit_transform(Xtr)
        Xte_s = self.scaler.transform(Xte)
        self.clf.fit(Xtr_s, ytr)
        self.auc_ = roc_auc_score(yte, self.clf.predict_proba(Xte_s)[:, 1])

        # Linear SHAP: exact for logistic regression, no heavy dependency path.
        import shap
        self._background = shap.maskers.Independent(Xtr_s, max_samples=Xtr_s.shape[0])
        self._explainer = shap.LinearExplainer(self.clf, self._background)
        return self

    def predict_default_prob(self, applicant: dict) -> float:
        x = np.array([[applicant[f] for f in FEATURES]])
        x_s = self.scaler.transform(x)
        return float(self.clf.predict_proba(x_s)[0, 1])

    def top_drivers(self, applicant: dict, k: int = 3) -> list[str]:
        """
        Return the human-readable reasons for the features that pushed this
        applicant's risk *up* the most (the legitimate adverse-action basis),
        ranked by SHAP magnitude.
        """
        x = np.array([[applicant[f] for f in FEATURES]])
        x_s = self.scaler.transform(x)
        shap_vals = self._explainer.shap_values(x_s)[0]
        # positive SHAP = pushes toward default (risk-increasing)
        order = np.argsort(shap_vals)[::-1]
        drivers = [
            REASON_PHRASING[FEATURES[i]]
            for i in order
            if shap_vals[i] > 0
        ]
        return drivers[:k]
