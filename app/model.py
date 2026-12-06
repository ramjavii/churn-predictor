"""Train, compare and save the churn model.

Run with:  python -m app.model

What it does:
  1. Builds the 23 features from the raw GitHub data (fixed snapshot date).
  2. Runs the 6 feature-selection methods on the training split only.
  3. Compares 3 models (Logistic Regression, Random Forest, Gradient Boosting)
     plus a one-line baseline rule with 5-fold cross-validation.
  4. Picks the best model by ROC-AUC, tunes its decision threshold for F1 on
     out-of-fold predictions, and evaluates it once on the held-out test set.
  5. Writes artifacts/model.pkl, artifacts/metrics.json, artifacts/scores.csv
     (every user's churn probability) and selected_features.json.
"""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from app.config import (
    ARTIFACTS,
    CHURN_WINDOW_DAYS,
    METRICS_PATH,
    MODEL_PATH,
    RECENT_ACTIVITY_FEATURES,
    SCORES_PATH,
    SELECTED_FEATURES_PATH,
    risk_tier,
    snapshot_date,
)
from app.features import FEATURE_COLS, compute_features, get_selected_features, load_raw_data, select_features
from app.transforms import log1p_clip

logger = logging.getLogger(__name__)

RANDOM_STATE = 42


def candidate_models() -> dict[str, Pipeline]:
    def pipe(clf):
        # log1p tames heavy-tailed counts (stars, followers, repo size); all features are >= 0.
        return Pipeline(
            [
                ("log", FunctionTransformer(log1p_clip, feature_names_out="one-to-one")),
                ("scaler", StandardScaler()),
                ("clf", clf),
            ]
        )

    return {
        "Logistic Regression": pipe(LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Random Forest": pipe(
            RandomForestClassifier(
                n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=RANDOM_STATE
            )
        ),
        "Gradient Boosting": pipe(
            GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, random_state=RANDOM_STATE)
        ),
    }


def _metrics(y_true, prob, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, prob)), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
    }


def _best_threshold(y_true, prob) -> float:
    grid = np.linspace(0.2, 0.8, 61)
    scores = [f1_score(y_true, (prob >= t).astype(int), zero_division=0) for t in grid]
    return round(float(grid[int(np.argmax(scores))]), 3)


def _baseline_rule(X: pd.DataFrame) -> np.ndarray:
    """Trivial rule: 'no public GitHub event in the last 90 days' => churn."""
    return (X["days_since_last_api_activity"] >= 91).astype(float).to_numpy()


def train_and_save() -> dict:
    raw = load_raw_data()
    df = compute_features(raw)
    snap = snapshot_date(raw)
    logger.info("Snapshot %s | %d users | churn rate %.1f%%", snap.date(), len(df), df["churned"].mean() * 100)

    # Feature selection uses the same 80/20 split internally, so the test set stays unseen.
    comparison, _ = select_features(df, random_state=RANDOM_STATE)
    selected = get_selected_features(comparison, min_consensus=3)
    logger.info("Selected %d features: %s", len(selected), selected)

    y = df["churned"].astype(int)
    idx_train, idx_test = train_test_split(df.index, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    X_train, X_test = df.loc[idx_train, selected], df.loc[idx_test, selected]
    y_train, y_test = y.loc[idx_train], y.loc[idx_test]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    comparison_rows = []
    oof_probs = {}
    for name, model in candidate_models().items():
        prob = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        oof_probs[name] = prob
        row = {"model": name, **_metrics(y_train, prob, 0.5)}
        comparison_rows.append(row)
        logger.info("CV %-20s AUC=%.3f F1=%.3f", name, row["roc_auc"], row["f1"])

    base_prob = _baseline_rule(df.loc[idx_train])
    comparison_rows.append({"model": "Baseline rule (no recent events)", **_metrics(y_train, base_prob, 0.5)})

    best_name = max((r for r in comparison_rows if not r["model"].startswith("Baseline")), key=lambda r: r["roc_auc"])[
        "model"
    ]
    threshold = _best_threshold(y_train, oof_probs[best_name])
    logger.info("Best model: %s (threshold %.2f)", best_name, threshold)

    best = clone(candidate_models()[best_name]).fit(X_train, y_train)
    test_prob = best.predict_proba(X_test)[:, 1]
    test_metrics = _metrics(y_test, test_prob, threshold)
    cm = confusion_matrix(y_test, (test_prob >= threshold).astype(int)).tolist()

    fpr, tpr, _ = roc_curve(y_test, test_prob)
    prec, rec, _ = precision_recall_curve(y_test, test_prob)

    perm = permutation_importance(
        best, X_test, y_test, scoring="roc_auc", n_repeats=20, random_state=RANDOM_STATE
    )
    importances = sorted(
        (
            {"feature": f, "importance": round(float(m), 4), "std": round(float(s), 4)}
            for f, m, s in zip(selected, perm.importances_mean, perm.importances_std)
        ),
        key=lambda d: d["importance"],
        reverse=True,
    )

    # Honesty check: how good is the model without the "recent events" features,
    # which overlap with the churn definition?
    no_recent = [f for f in FEATURE_COLS if f not in RECENT_ACTIVITY_FEATURES]
    ablation_model = candidate_models()[best_name]
    ablation_prob = cross_val_predict(ablation_model, df.loc[idx_train, no_recent], y_train, cv=cv, method="predict_proba")[
        :, 1
    ]
    ablation = {
        "features_removed": RECENT_ACTIVITY_FEATURES,
        "cv_roc_auc": round(float(roc_auc_score(y_train, ablation_prob)), 4),
    }

    # Final model: refit on all data so the dashboard scores everyone with the most information.
    final = clone(candidate_models()[best_name]).fit(df[selected], y)
    all_prob = final.predict_proba(df[selected])[:, 1]
    scores = pd.DataFrame(
        {
            "user_id": df.index,
            "username": df["username"],
            "churn_probability": np.round(all_prob, 4),
            "risk_tier": [risk_tier(p) for p in all_prob],
            "churned_label": y,
            "in_test_set": df.index.isin(idx_test),
        }
    )

    metrics = {
        "snapshot_date": snap.strftime("%Y-%m-%d"),
        "churn_definition": f"No code push in the {CHURN_WINDOW_DAYS} days before the snapshot date",
        "n_users": int(len(df)),
        "churn_rate": round(float(y.mean()), 4),
        "selected_features": selected,
        "best_model": best_name,
        "threshold": threshold,
        "cv_comparison": comparison_rows,
        "test_metrics": test_metrics,
        "confusion_matrix": cm,
        "roc_curve": {"fpr": np.round(fpr, 4).tolist(), "tpr": np.round(tpr, 4).tolist()},
        "pr_curve": {"precision": np.round(prec, 4).tolist(), "recall": np.round(rec, 4).tolist()},
        "feature_importance": importances,
        "ablation_without_recent_activity": ablation,
        "feature_selection": comparison.to_dict(orient="records"),
    }

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": final, "features": selected, "threshold": threshold, "name": best_name}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    scores.to_csv(SCORES_PATH, index=False)
    SELECTED_FEATURES_PATH.write_text(json.dumps(selected, indent=2))

    _print_summary(metrics)
    return metrics


def _print_summary(m: dict) -> None:
    print("\n" + "=" * 64)
    print(f"  Snapshot {m['snapshot_date']}  |  {m['n_users']} users  |  churn rate {m['churn_rate']:.1%}")
    print("-" * 64)
    print(f"  {'5-fold CV (train split)':<34}{'AUC':>7}{'F1':>7}{'Acc':>7}")
    for r in m["cv_comparison"]:
        print(f"  {r['model']:<34}{r['roc_auc']:>7.3f}{r['f1']:>7.3f}{r['accuracy']:>7.3f}")
    t = m["test_metrics"]
    print("-" * 64)
    print(f"  Best: {m['best_model']} (threshold {m['threshold']})")
    print(
        f"  Held-out test: AUC {t['roc_auc']:.3f}  F1 {t['f1']:.3f}  "
        f"Precision {t['precision']:.3f}  Recall {t['recall']:.3f}"
    )
    print(f"  Without recent-activity features: CV AUC {m['ablation_without_recent_activity']['cv_roc_auc']:.3f}")
    print("=" * 64 + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    train_and_save()
