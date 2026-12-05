def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["users"] == 300


def test_dashboard_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Churn Predictor" in r.text
    assert client.get("/static/vendor/chart.umd.js").status_code == 200


def test_overview(client):
    o = client.get("/api/overview").json()
    assert sum(o["tiers"].values()) == 300
    assert sum(b["count"] for b in o["probability_histogram"]) == 300
    assert 0.5 < o["test_metrics"]["roc_auc"] <= 1


def test_model_report_beats_baseline(client):
    m = client.get("/api/model").json()
    best = next(r for r in m["cv_comparison"] if r["model"] == m["best_model"])
    base = next(r for r in m["cv_comparison"] if r["model"].startswith("Baseline"))
    assert best["roc_auc"] > base["roc_auc"]


def test_users_sorted_and_filtered(client):
    users = client.get("/api/users").json()
    probs = [u["churn_probability"] for u in users]
    assert probs == sorted(probs, reverse=True)
    high = client.get("/api/users", params={"tier": "high"}).json()
    assert high and all(u["risk_tier"] == "high" for u in high)
    assert client.get("/api/users", params={"tier": "bogus"}).status_code == 422


def test_user_detail(client):
    d = client.get("/api/users/42").json()
    assert d["username"] == "sam"
    assert 0 <= d["churn_probability"] <= 1
    assert d["drivers"] and d["actions"]
    assert d["recommendations"]["user_id"] == 42
    assert client.get("/api/users/9999").status_code == 404


def test_predict_partial_input(client):
    r = client.post("/predict", json={})
    assert r.status_code == 200
    active = client.post("/predict", json={"days_since_last_api_activity": 1, "distinct_event_types_count": 6,
                                           "push_to_total_events_ratio": 0.6, "profile_staleness_days": 2}).json()
    inactive = client.post("/predict", json={"has_no_repos": 1, "aggregate_codebase_footprint_kb": 0,
                                             "profile_staleness_days": 2000}).json()
    assert active["churn_probability"] < inactive["churn_probability"]


def test_predict_full_legacy_payload(client):
    payload = {
        "follower_to_following_ratio": 1.5, "stars_per_repository": 12.3, "fork_to_repo_ratio": 0.2,
        "open_issues_per_repo": 3.1, "code_to_profile_age_ratio": 0.05, "push_to_total_events_ratio": 0.8,
        "repos_per_year": 4.2, "days_since_last_api_activity": 15.0, "average_days_between_events": 3.5,
        "profile_staleness_days": 30.0, "total_community_validation_count": 150.0, "total_starred_by_user": 45.0,
        "total_organization_connections": 2.0, "aggregate_codebase_footprint_kb": 50000.0,
        "distinct_event_types_count": 8.0, "has_no_repos": 0.0, "is_b2b_affiliated": 1.0,
        "has_invested_profile": 1.0, "is_actively_hireable": 1.0, "has_external_gists": 1.0,
        "degree_centrality": 0.85, "betweenness_centrality": 0.0005, "pagerank": 0.005,
    }
    r = client.post("/predict", json=payload).json()
    assert r["risk_tier"] == "low"


def test_recommend(client):
    r = client.post("/recommend", json={"user_id": 5, "top_n": 3}).json()
    assert "insight" in r and "churn_probability" in r
