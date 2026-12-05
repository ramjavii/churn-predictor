"""Shared paths and settings for the churn predictor."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "github_users.csv"
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "model.pkl"
METRICS_PATH = ARTIFACTS / "metrics.json"
SCORES_PATH = ARTIFACTS / "scores.csv"
SELECTED_FEATURES_PATH = ROOT / "selected_features.json"

# A user is labelled "churned" if they have not pushed code for this many days.
CHURN_WINDOW_DAYS = 180

# Risk tiers used by the dashboard and the prescriptions engine.
RISK_TIERS = [(0.7, "high"), (0.4, "medium"), (0.0, "low")]

# Features that come from the GitHub Events API (last 90 days only). They overlap
# heavily with the label definition, so we report a score without them as well.
RECENT_ACTIVITY_FEATURES = [
    "days_since_last_api_activity",
    "push_to_total_events_ratio",
    "average_days_between_events",
    "distinct_event_types_count",
]


def snapshot_date(raw: pd.DataFrame) -> pd.Timestamp:
    """Date the data was collected: the latest timestamp seen in the raw data."""
    cols = [c for c in ("most_recent_event", "most_recent_repo_push", "updated_at") if c in raw.columns]
    stamps = [pd.to_datetime(raw[c], errors="coerce", utc=True).max() for c in cols]
    stamps = [s for s in stamps if pd.notna(s)]
    return max(stamps) if stamps else pd.Timestamp.now(tz="utc")


def risk_tier(prob: float) -> str:
    for threshold, name in RISK_TIERS:
        if prob >= threshold:
            return name
    return "low"


# Human-readable names for the dashboard and explanations.
FEATURE_LABELS = {
    "follower_to_following_ratio": "Followers per following",
    "stars_per_repository": "Stars per repo",
    "fork_to_repo_ratio": "Forked repos share",
    "open_issues_per_repo": "Open issues per repo",
    "code_to_profile_age_ratio": "Repos per day of account age",
    "push_to_total_events_ratio": "Push share of recent events",
    "repos_per_year": "Repos created per year",
    "days_since_last_api_activity": "Days since last public event",
    "average_days_between_events": "Avg days between events",
    "profile_staleness_days": "Days since profile update",
    "total_community_validation_count": "Stars received (total)",
    "total_starred_by_user": "Repos starred by user",
    "total_organization_connections": "Organizations joined",
    "aggregate_codebase_footprint_kb": "Total code size (KB)",
    "distinct_event_types_count": "Kinds of recent activity",
    "has_no_repos": "Has no repos",
    "is_b2b_affiliated": "Lists a company",
    "has_invested_profile": "Has a filled-in profile",
    "is_actively_hireable": "Marked as hireable",
    "has_external_gists": "Has gists",
    "degree_centrality": "Community connections",
    "betweenness_centrality": "Bridge between communities",
    "pagerank": "Community influence",
}
