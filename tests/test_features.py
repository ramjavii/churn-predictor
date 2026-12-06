import pandas as pd

from app.config import snapshot_date
from app.features import FEATURE_COLS, compute_features, load_raw_data


def test_snapshot_date_is_data_collection_date():
    raw = load_raw_data()
    assert snapshot_date(raw).strftime("%Y-%m-%d") == "2026-06-15"


def test_features_are_stable_over_time():
    """Labels must not drift with the day the code is run (old bug: used 'now')."""
    raw = load_raw_data()
    a = compute_features(raw)
    b = compute_features(raw)
    assert a["churned"].mean() == b["churned"].mean()
    assert round(a["churned"].mean(), 3) == 0.397


def test_all_features_present_and_finite():
    df = compute_features(load_raw_data())
    assert set(FEATURE_COLS) <= set(df.columns)
    assert df[FEATURE_COLS].notna().all().all()
    assert (df[FEATURE_COLS] >= 0).all().all()
    assert df["days_since_last_api_activity"].max() <= 91


def test_churn_label_definition():
    raw = load_raw_data()
    df = compute_features(raw, today=pd.Timestamp("2026-06-15", tz="utc"))
    assert ((df["days_since_last_code_push"] > 180) == df["churned"].astype(bool)).all()
