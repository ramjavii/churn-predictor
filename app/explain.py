"""Per-user reason codes: why is this user at risk?

Model-agnostic and dependency-free. For each feature we ask: "if this user looked
like a typical retained user on this one feature, how much would the churn
probability change?" Positive impact = the feature pushes risk up.

(The idea comes from the SHAP/explanations module planned in the old
chrun_predictor repo. SHAP could replace this later; see docs/IMPROVEMENTS.md.)
"""

import numpy as np
import pandas as pd

from app.config import FEATURE_LABELS


def reference_profile(features: pd.DataFrame, labels: pd.Series, columns: list[str]) -> pd.Series:
    """Median feature values of retained (not churned) users."""
    return features.loc[labels == 0, columns].median()


def explain_user(pipeline, row: pd.DataFrame, reference: pd.Series, top_n: int = 5) -> list[dict]:
    columns = list(reference.index)
    base = row[columns].iloc[[0]]
    p_user = float(pipeline.predict_proba(base)[0, 1])

    variants = pd.concat([base] * len(columns), ignore_index=True)
    for i, col in enumerate(columns):
        variants.loc[i, col] = reference[col]
    p_variants = pipeline.predict_proba(variants)[:, 1]

    drivers = []
    for col, p_ref in zip(columns, p_variants):
        impact = p_user - float(p_ref)
        drivers.append(
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "value": _clean(base[col].iloc[0]),
                "typical_retained_value": _clean(reference[col]),
                "impact": round(impact, 4),
                "direction": "raises risk" if impact > 0 else "lowers risk",
            }
        )
    drivers.sort(key=lambda d: abs(d["impact"]), reverse=True)
    return drivers[:top_n]


def _clean(v):
    v = float(v)
    if np.isfinite(v) and v == int(v):
        return int(v)
    return round(v, 4)
