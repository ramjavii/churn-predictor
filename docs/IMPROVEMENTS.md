# Improvements: what changed, and what to do next

## Fixed in this version

| Problem | Effect | Fix |
|---|---|---|
| Features and labels used **today's date** instead of the date the data was scraped | Churn rate silently drifted from 39.7% (June) to ~80% (December); every result changed daily | Fixed snapshot date taken from the data (`app/config.py`) |
| Betweenness centrality used random sampling with no seed | Features, selected features and metrics changed on every run | `seed=42` |
| "No events" was encoded as **9999 days** | Distorted scaling for linear models | Capped at 91 days (the Events API window) |
| "Average days between events" divided **account age** by **90 days of events** | Values like 6,690 days that meant nothing | Spread events over the 90-day window |
| Only one model, one split, no baseline | Couldn't tell if the model was any good | 3 models × 5-fold CV + a baseline rule + held-out test + ablation |
| Fixed 0.5 threshold | Not tuned for the class balance | Threshold tuned for F1 on out-of-fold predictions |
| Model and scaler saved separately | Easy to mismatch | One sklearn `Pipeline` (log1p → scale → model) |
| `/predict` required all 23 values | Awkward to use | Every field optional; missing values use the median |
| No explanations or actions | A score with no "why" or "what now" | Per-user reason codes + prescriptions engine |
| No tests, no CI, no lint | Regressions go unnoticed | 16 pytest tests, ruff, GitHub Actions |
| `scipy` used but not in requirements | Could break a fresh install | Added |
| No visuals outside the notebook | Hard to show results | Interactive dashboard at `/` |

Results went from accuracy 68% / F1 0.66 (old README) to CV ROC-AUC 0.87 / accuracy 78% / F1 0.74. The test set is only 60 users, so treat any single number as ±5 points.

## Recommended next steps (most valuable first)

1. **More data.** 300 users is the biggest limit. Scraping 2,000–5,000 users would make every number more trustworthy.
   *Needs:* a GitHub personal access token (classic, no scopes needed) in `.env` as `GITHUB_TOKEN`. Without a token GitHub allows 60 requests/hour; with one, 5,000/hour.
2. **A truly predictive setup.** Today the features and the label are measured at the same moment, and some features (recent events) overlap with the label. To predict the *future*: compute features from data up to date T, and label churn from what happens between T and T+180 days. This needs two scrapes six months apart, or the GH Archive dataset (free, on Google BigQuery) to reconstruct history.
3. **Better user sample.** The 300 users are GitHub user IDs 1–338, almost all accounts from 2007–2008, which are not representative of GitHub today. Sample random user IDs or recent sign-ups instead.
4. **SHAP explanations.** `app/explain.py` uses a simple one-feature-at-a-time comparison. Correlated features can give odd results (for example a "days since last event" value that seems to *lower* risk). SHAP (`pip install shap`) handles this properly; it was planned in the old chrun_predictor design.
5. **Calibrated probabilities.** Wrap the model in `CalibratedClassifierCV` so "70%" really means 70% of such users churn. Worth doing once there is more data.
6. **Track model versions.** Save each training run's metrics with a date (or use MLflow) so you can see whether changes help.
7. **Refresh the notebook.** `notebooks/churn_analysis.ipynb` still shows outputs from the old pipeline. Re-run it so its numbers match.
8. **Real customer data (the SaaS roadmap).** The design in [saas-roadmap/](saas-roadmap/) describes event ingestion, Stripe webhooks and a PostgreSQL feature store for SaaS customers. If you want this app to work for a real product, that's the path.
   *Needs:* a Stripe API key + webhook secret (test mode is fine) and a PostgreSQL database.
9. **Deploy it.** The Docker image runs anywhere (Render, Railway, Fly.io, Google Cloud Run). Free tiers are enough for a demo link to share.
   *Needs:* an account on one of those platforms.
10. **Scheduled retraining.** A weekly GitHub Action that re-scrapes and retrains, once a token is stored as a repository secret.
