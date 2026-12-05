# Churn Predictor

**Final Project · Intro to Data Science · Prof. Yrupe Fresco**

Predicts which GitHub users will stop contributing, explains **why** each one is at risk, and suggests **what to do about it**, all in an interactive dashboard. Built on real GitHub API data for 300 users.

![Dashboard overview](docs/img/dashboard-overview.png)

## Quick start

```bash
git clone https://github.com/ramjavii/churn-predictor.git
cd churn-predictor
docker compose up
```

Open **http://localhost:8000** for the dashboard, or **http://localhost:8000/docs** for the API.

Without Docker:

```bash
pip install -r requirements.txt
python -m app.model                 # train (≈5 s, uses the cached CSV, no API key needed)
uvicorn app.main:app --reload       # then open http://localhost:8000
```

## What you get

| | |
|---|---|
| **Risk overview** | KPI tiles, histogram of churn probability by risk tier, and a "user map" that places every user by behaviour (click a dot to open them). |
| **Users ranked by risk** | Filter by tier, search by username, click any user. |
| **Why this score** | Per-user reason codes: how much each feature pushes this user's risk up or down compared with a typical retained user. |
| **Recommended actions** | A prescriptions engine turns the top risk drivers into concrete retention actions. |
| **What similar users do** | SVD recommender: languages and activities of similar users who stayed. |
| **What-if simulator** | Sliders for every model feature; the churn probability updates live. Load any user into it. |
| **Model report** | Feature importance, 5-fold comparison of 3 models against a baseline, ROC curve, and an honest note on what the numbers mean. |

![User detail](docs/img/dashboard-user.png)

![Simulator and model report](docs/img/dashboard-model.png)

## How it works

```
GitHub API ─► scraper.py ─► data/raw/github_users.csv (300 users, snapshot 2026-06-15)
                                   │
                          features.py ─► 23 features + churn label (no push in 180 days)
                                   │      └─ network_analysis.py ─► degree / betweenness / PageRank
                                   │
                          features.py ─► 6 selection methods (variance, correlation, ANOVA, RFE, DT, RF)
                                   │      → features chosen by ≥ 3 methods
                                   │
                          model.py   ─► log1p → scale → {LogReg, RandomForest, GradientBoosting}
                                   │      5-fold CV, best by ROC-AUC, F1-tuned threshold,
                                   │      held-out test, permutation importance, ablation
                                   │      → artifacts/model.pkl, metrics.json, scores.csv
                                   │
                          main.py    ─► FastAPI: dashboard + JSON API
                                          ├─ explain.py        per-user reason codes
                                          ├─ prescriptions.py  retention actions
                                          └─ recommender.py    SVD "similar retained users"
```

## Results

Data snapshot 2026-06-15 · 300 users · 39.7% churned.

| Model | CV ROC-AUC | CV F1 | CV accuracy |
|---|---|---|---|
| **Logistic Regression** (selected) | **0.873** | 0.743 | 0.775 |
| Random Forest | 0.862 | 0.728 | 0.767 |
| Gradient Boosting | 0.847 | 0.692 | 0.762 |
| Baseline rule: "no public events in 90 days" | 0.755 | 0.716 | 0.742 |

Held-out test set (60 users): ROC-AUC 0.79, recall 83%, precision 56% at threshold 0.42.
Without the four "recent events" features the model still reaches CV ROC-AUC 0.83.

`python -m app.model` prints this table; exact numbers are also in `artifacts/metrics.json` and the dashboard.

**Read these honestly.** The label is "no code push in 180 days", and some features come from the last 90 days of events, so they partly describe the label. That's why the baseline rule and the ablation are reported next to the model. With 300 users, test scores move by several points between splits. See [docs/IMPROVEMENTS.md](docs/IMPROVEMENTS.md) for what would make this stronger.

## API

| Endpoint | Method | What it does |
|---|---|---|
| `/` | GET | Dashboard |
| `/health` | GET | Health check |
| `/predict` | POST | Score one user. **Every field is optional**; missing ones use the population median. Returns probability, tier, drivers and actions. |
| `/recommend` | POST | `{"user_id": 42, "top_n": 3}` → SVD language/activity suggestions |
| `/api/overview` | GET | KPIs, tier counts, probability histogram |
| `/api/users` | GET | Users ranked by risk (`?tier=high&q=sam`) |
| `/api/users/{id}` | GET | One user: profile, probability, drivers, actions, recommendations |
| `/api/model` | GET | Full model report (comparison, ROC, importance, ablation, feature selection) |
| `/api/user-map` | GET | 2-D PCA coordinates for the user map |
| `/api/feature-ranges` | GET | Slider ranges for the simulator |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"has_no_repos": 0, "profile_staleness_days": 400, "distinct_event_types_count": 1}'
```

```json
{
  "churn_probability": 0.58,
  "churned": true,
  "risk_tier": "medium",
  "drivers": [{"label": "Days since profile update", "value": 400, "typical_retained_value": 17, "impact": 0.20, "direction": "raises risk"}, "..."],
  "actions": [{"action": "Prompt a profile refresh", "why": "...", "priority": "medium"}, "..."]
}
```

## Feature selection: 6 methods compared

| Method | Implementation |
|---|---|
| Filter: variance | `VarianceThreshold(0.01)` |
| Filter: correlation | Pearson \|r\| > 0.9 |
| Filter: ANOVA | `SelectKBest(f_classif)` |
| Wrapper: RFE | `RFE(LogisticRegression, k=5)` |
| Embedded: decision tree | `DecisionTreeClassifier(max_depth=5)` |
| Embedded: random forest | `RandomForest(n=100, balanced)` |

Features chosen by at least 3 of 6 methods are used. Selection runs on the training split only, so the test set stays unseen. Run `python app/features.py` for the full tables.

## Extensions

- **PCA** (`app/pca_analysis.py`): compression to 95% variance vs. original features. The dashboard's user map uses a 2-D PCA projection.
- **SVD recommender** (`app/recommender.py`): user × (language + activity) matrix; finds similar retained users and suggests what they do.
- **Network analysis** (`app/network_analysis.py`): 300-node co-interest graph; degree, betweenness and PageRank become features.
- **Explanations + prescriptions** (`app/explain.py`, `app/prescriptions.py`): per-user reason codes and rule-based retention actions.

## Project structure

```
churn-predictor/
├── app/
│   ├── config.py            # paths, snapshot date, churn window, risk tiers, labels
│   ├── scraper.py           # GitHub API fetcher
│   ├── features.py          # 23 features + 6 selection methods
│   ├── network_analysis.py  # co-interest graph + centralities
│   ├── model.py             # model comparison, training, metrics
│   ├── transforms.py        # log1p transform used in the model pipeline
│   ├── explain.py           # per-user reason codes
│   ├── prescriptions.py     # retention actions
│   ├── recommender.py       # SVD recommender
│   ├── pca_analysis.py      # PCA study
│   ├── main.py              # FastAPI app
│   └── static/              # dashboard (HTML + bundled Chart.js, works offline)
├── data/                    # raw CSV, processed features, PCA plots
├── notebooks/churn_analysis.ipynb
├── tests/                   # pytest suite (features, API, prescriptions)
├── docs/
│   ├── IMPROVEMENTS.md      # what to do next, and what needs an API key
│   ├── saas-roadmap/        # design docs carried over from the old chrun_predictor repo
│   └── img/                 # screenshots
├── .github/workflows/ci.yml # lint + train + test on every push
├── Dockerfile, docker-compose.yml
└── requirements.txt, requirements-dev.txt, pyproject.toml
```

## Development

```bash
pip install -r requirements-dev.txt
ruff check app tests
pytest -q          # trains automatically if no model is saved yet
```

## Re-scraping data

Needs a GitHub token (a classic token with no scopes is enough for public data):

```bash
echo "GITHUB_TOKEN=ghp_your_token_here" > .env
python app/scraper.py 300
python -m app.model
```

## History

This repo now also contains the useful parts of the earlier **chrun_predictor** prototype (a SaaS customer-churn design). Its explanation and prescriptions ideas are implemented here (`explain.py`, `prescriptions.py`), its test/lint/CI setup was adopted, and its design documents live in [docs/saas-roadmap/](docs/saas-roadmap/). Its code was not copied over: it could not run (the database models were never committed) and it targeted a different dataset.

## Tech stack

Python 3.11+ · FastAPI · scikit-learn · pandas · networkx · SciPy · Chart.js · Docker · GitHub Actions
