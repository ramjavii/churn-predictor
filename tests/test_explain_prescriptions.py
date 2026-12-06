from app.prescriptions import ACTIONS, prescribe


def _driver(feature, impact):
    return {"feature": feature, "label": feature, "impact": impact}


def test_low_risk_gets_no_intervention():
    actions = prescribe([_driver("has_no_repos", 0.3)], churn_probability=0.1)
    assert actions[0]["priority"] == "low"


def test_high_risk_maps_drivers_to_actions():
    drivers = [_driver("has_no_repos", 0.3), _driver("pagerank", 0.1), _driver("profile_staleness_days", -0.2)]
    actions = prescribe(drivers, churn_probability=0.9)
    titles = [a["action"] for a in actions]
    assert titles[0] == ACTIONS["has_no_repos"][0]
    assert ACTIONS["profile_staleness_days"][0] not in titles  # lowers risk -> no action
    assert all(a["priority"] == "high" for a in actions)


def test_fallback_when_no_known_driver():
    actions = prescribe([_driver("unknown_feature", 0.5)], churn_probability=0.5)
    assert actions[0]["action"] == "Reach out personally"
