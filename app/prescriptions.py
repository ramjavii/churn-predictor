"""Rule-based retention actions (the "prescriptions engine").

Turns the top risk drivers from app.explain into concrete actions. Ported from the
design of the prescriptions module in the old chrun_predictor repo, adapted to
GitHub users.
"""

ACTIONS = {
    "days_since_last_api_activity": (
        "Send a re-engagement nudge",
        "No public activity recently. A short email pointing to issues labelled "
        "'good first issue' in their languages is the cheapest way back in.",
    ),
    "average_days_between_events": (
        "Build a habit loop",
        "Activity is sparse. Suggest a weekly goal (for example one commit or review a week) and send streak reminders.",
    ),
    "push_to_total_events_ratio": (
        "Help them ship code again",
        "Few recent events are pushes. Offer templates or starter repos so it is quick to push something new.",
    ),
    "distinct_event_types_count": (
        "Widen how they participate",
        "They use few kinds of GitHub features. Invite them to review pull requests, open issues or join Discussions.",
    ),
    "profile_staleness_days": (
        "Prompt a profile refresh",
        "The profile has not changed in a long time. A 'complete your profile' prompt (bio, README, pinned repos) re-engages.",
    ),
    "pagerank": (
        "Connect them to the community",
        "They sit on the edge of the community graph. Recommend active projects and people in their languages.",
    ),
    "degree_centrality": (
        "Introduce them to similar developers",
        "They share few interests with others. Suggest people and repos with overlapping languages to follow.",
    ),
    "total_community_validation_count": (
        "Give their work visibility",
        "Their repos get little recognition. Feature their projects in a newsletter or showcase.",
    ),
    "follower_to_following_ratio": (
        "Grow their audience",
        "Few people follow their work. Encourage a profile README and sharing releases.",
    ),
    "aggregate_codebase_footprint_kb": (
        "Encourage a new project",
        "They have little code on GitHub. Offer a guided project or challenge to start something new.",
    ),
    "repos_per_year": (
        "Encourage a new project",
        "They rarely create repos. Offer a guided project or challenge to start something new.",
    ),
    "has_no_repos": (
        "Onboard them to their first repo",
        "They have no repos yet. A step-by-step first-repo walkthrough is the best retention lever.",
    ),
    "has_external_gists": (
        "Suggest sharing snippets",
        "Gists are a low-effort way to share. Suggest turning a useful snippet into a gist.",
    ),
}

FALLBACK = (
    "Reach out personally",
    "No single driver dominates. A short personal check-in works best for this user.",
)


def prescribe(drivers: list[dict], churn_probability: float, max_actions: int = 3) -> list[dict]:
    if churn_probability < 0.4:
        return [
            {
                "action": "Keep doing what works",
                "why": "Low risk. No intervention needed; include them in regular community updates.",
                "priority": "low",
                "based_on": None,
            }
        ]
    priority = "high" if churn_probability >= 0.7 else "medium"
    seen, out = set(), []
    for d in drivers:
        if d["impact"] <= 0 or d["feature"] not in ACTIONS:
            continue
        title, why = ACTIONS[d["feature"]]
        if title in seen:
            continue
        seen.add(title)
        out.append({"action": title, "why": why, "priority": priority, "based_on": d["label"]})
        if len(out) >= max_actions:
            break
    if not out:
        title, why = FALLBACK
        out.append({"action": title, "why": why, "priority": priority, "based_on": None})
    return out
