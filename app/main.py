"""FastAPI app: churn API + visual dashboard.

Run:  uvicorn app.main:app --reload     then open http://localhost:8000
"""

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, create_model

from app import recommender
from app.config import (
    FEATURE_LABELS,
    METRICS_PATH,
    MODEL_PATH,
    risk_tier,
)
from app.explain import explain_user, reference_profile
from app.features import FEATURE_COLS, compute_features, load_raw_data
from app.prescriptions import prescribe

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("api")

STATIC = Path(__file__).parent / "static"


class State:
    pipeline = None
    features: list[str] = []
    threshold: float = 0.5
    model_name: str = ""
    metrics: dict = {}
    raw: pd.DataFrame | None = None
    df: pd.DataFrame | None = None
    probs: np.ndarray | None = None
    reference: pd.Series | None = None
    medians: pd.Series | None = None
    user_map: list[dict] = []
    recommender_ready: bool = False


S = State()


def load_state() -> None:
    if not MODEL_PATH.exists():
        logger.warning("No trained model found, training now (takes a few seconds)...")
        from app.model import train_and_save

        train_and_save()

    bundle = joblib.load(MODEL_PATH)
    S.pipeline, S.features = bundle["pipeline"], bundle["features"]
    S.threshold, S.model_name = bundle["threshold"], bundle["name"]
    S.metrics = json.loads(METRICS_PATH.read_text())

    S.raw = load_raw_data()
    S.df = compute_features(S.raw)
    S.probs = S.pipeline.predict_proba(S.df[S.features])[:, 1]
    S.reference = reference_profile(S.df, S.df["churned"], S.features)
    S.medians = S.df[FEATURE_COLS].median()
    S.user_map = _user_map()

    try:
        recommender.init_from(S.raw, S.df["churned"].values)
        S.recommender_ready = True
    except Exception as e:  # recommender is optional
        logger.warning("Recommender not available: %s", e)

    logger.info("Loaded %s using %d features; %d users scored", S.model_name, len(S.features), len(S.df))


def _user_map() -> list[dict]:
    """2-D PCA projection of users (same transform the model sees) for the scatter plot."""
    from sklearn.decomposition import PCA

    pre = S.pipeline[:-1]  # log + scaler
    X = pre.transform(S.df[S.features])
    xy = PCA(n_components=2, random_state=42).fit_transform(X)
    return [
        {"user_id": int(i), "username": u, "x": round(float(a), 3), "y": round(float(b), 3), "p": round(float(p), 4)}
        for i, (u, (a, b), p) in enumerate(zip(S.df["username"], xy, S.probs))
    ]


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_state()
    yield


app = FastAPI(
    title="Churn Predictor",
    description="Predicts which GitHub users will stop contributing, explains why, and suggests retention actions.",
    version="3.0.0",
    lifespan=lifespan,
)


app.mount("/static", StaticFiles(directory=STATIC), name="static")

# ---------- Schemas ----------

# Every feature is optional: anything you leave out is filled with the population median.
ChurnInput = create_model(
    "ChurnInput",
    **{f: (float | None, Field(default=None, description=FEATURE_LABELS.get(f, f))) for f in FEATURE_COLS},
)


class RecommendInput(BaseModel):
    user_id: int
    top_n: int = 5


# ---------- Helpers ----------


def _user_or_404(user_id: int) -> None:
    if user_id < 0 or user_id >= len(S.df):
        raise HTTPException(404, f"User {user_id} not found (valid: 0-{len(S.df) - 1})")


def _days(v) -> int | None:
    return None if v >= 9999 else int(v)


def _score_row(row: pd.DataFrame) -> dict:
    prob = float(S.pipeline.predict_proba(row[S.features])[0, 1])
    drivers = explain_user(S.pipeline, row, S.reference)
    return {
        "churn_probability": round(prob, 4),
        "churned": prob >= S.threshold,
        "risk_tier": risk_tier(prob),
        "drivers": drivers,
        "actions": prescribe(drivers, prob),
    }


# ---------- Pages ----------


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model": S.model_name, "users": 0 if S.df is None else len(S.df)}


# ---------- Dashboard data ----------


@app.get("/api/overview")
def overview():
    tiers = pd.Series([risk_tier(p) for p in S.probs]).value_counts()
    hist, edges = np.histogram(S.probs, bins=10, range=(0, 1))
    t = S.metrics["test_metrics"]
    return {
        "snapshot_date": S.metrics["snapshot_date"],
        "churn_definition": S.metrics["churn_definition"],
        "n_users": len(S.df),
        "churn_rate": S.metrics["churn_rate"],
        "model": S.model_name,
        "threshold": S.threshold,
        "test_metrics": t,
        "tiers": {k: int(tiers.get(k, 0)) for k in ("high", "medium", "low")},
        "probability_histogram": [
            {"from": round(float(a), 1), "to": round(float(b), 1), "count": int(c)}
            for a, b, c in zip(edges[:-1], edges[1:], hist)
        ],
    }


@app.get("/api/model")
def model_report():
    m = dict(S.metrics)
    m["feature_importance"] = [{**d, "label": FEATURE_LABELS.get(d["feature"], d["feature"])} for d in m["feature_importance"]]
    return m


@app.get("/api/user-map")
def user_map():
    return S.user_map


@app.get("/api/users")
def list_users(
    tier: str | None = Query(None, pattern="^(high|medium|low)$"),
    q: str | None = None,
    limit: int = Query(300, ge=1, le=1000),
):
    out = pd.DataFrame(
        {
            "user_id": range(len(S.df)),
            "username": S.df["username"],
            "churn_probability": np.round(S.probs, 4),
            "risk_tier": [risk_tier(p) for p in S.probs],
            "followers": S.raw["followers"].fillna(0).astype(int),
            "public_repos": S.raw["public_repos"].fillna(0).astype(int),
            "days_since_last_push": S.df["days_since_last_code_push"].astype(int),
        }
    )
    out["days_since_last_push"] = out["days_since_last_push"].astype(object).where(out["days_since_last_push"] < 9999, None)
    if tier:
        out = out[out["risk_tier"] == tier]
    if q:
        out = out[out["username"].str.contains(q, case=False, na=False)]
    return out.sort_values("churn_probability", ascending=False).head(limit).to_dict(orient="records")


@app.get("/api/users/{user_id}")
def user_detail(user_id: int):
    _user_or_404(user_id)
    raw = S.raw.iloc[user_id]
    result = _score_row(S.df.iloc[[user_id]])
    rec = recommender.recommend(user_id, top_n=5) if S.recommender_ready else None
    langs = [s for s in str(raw.get("repo_languages") or "").split("|") if s and s != "nan"]
    return {
        "user_id": user_id,
        "username": raw["username"],
        "name": None if pd.isna(raw.get("name")) else raw.get("name"),
        "profile_url": f"https://github.com/{raw['username']}",
        "followers": int(raw.get("followers") or 0),
        "public_repos": int(raw.get("public_repos") or 0),
        "stars_received": int(raw.get("total_stars_received") or 0),
        "languages": langs,
        "days_since_last_push": _days(S.df.iloc[user_id]["days_since_last_code_push"]),
        "actually_churned": bool(S.df.iloc[user_id]["churned"]),
        **result,
        "feature_values": {f: float(S.df.iloc[user_id][f]) for f in S.features},
        "recommendations": rec,
    }


@app.get("/api/feature-ranges")
def feature_ranges():
    """Percentiles per feature, used by the what-if simulator."""
    out = []
    for f in S.features:
        col = S.df[f]
        out.append(
            {
                "feature": f,
                "label": FEATURE_LABELS.get(f, f),
                "min": float(col.quantile(0.02)),
                "max": float(col.quantile(0.98)),
                "median": float(col.median()),
                "binary": bool(set(col.unique()) <= {0, 1}),
            }
        )
    return out


# ---------- Prediction API ----------


@app.post("/predict")
def predict(payload: ChurnInput):  # type: ignore[valid-type]
    """Score one user. Any feature you leave out is filled with the population median."""
    values = {k: (v if v is not None else float(S.medians[k])) for k, v in payload.model_dump().items()}
    row = pd.DataFrame([values])
    return _score_row(row)


@app.post("/recommend")
def recommend_endpoint(payload: RecommendInput):
    if not S.recommender_ready:
        raise HTTPException(503, "Recommender not initialized.")
    _user_or_404(payload.user_id)
    result = recommender.recommend(payload.user_id, top_n=payload.top_n)
    result["churn_probability"] = round(float(S.probs[payload.user_id]), 4)
    return result
