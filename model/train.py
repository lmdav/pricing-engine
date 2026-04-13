"""Train the XGBoost pricing regressor on synthetic history.

Run standalone:   python -m model.train
Or implicitly:    FastAPI lifespan invokes train() on first boot.
"""
from __future__ import annotations

import json
import logging
import pickle
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from data.synthetic_generator import (
    COMPETITOR_TIERS,
    generate_full_history,
    lead_time_factor,
)
from features.engineering import FEATURE_NAMES

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
FEATURES_PATH = ARTIFACTS_DIR / "feature_names.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


_LEAD_VARIANTS = (0, 7, 30)


def _history_to_training_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Map the synthetic history DataFrame to (X, y) in FEATURE_NAMES order.

    **Label** is the property's **actual nightly rate** — which in the
    generator already bakes in tier, event lift, compression, and noise.
    Training against this per-property target (instead of a market-average
    synthetic quantity) is what teaches the model property-level
    differentiation: a luxury and a budget operator in the same market
    should not receive identical recommendations.

    **`base_rate`** at training time is the property's **long-run median rate**
    (constant across all nights for a given property) — a stable reference
    for "what this operator typically charges." At inference, callers pass
    their own `base_rate`, which plays the same role.

    **Lead-time augmentation.** The raw history is a snapshot of each night
    "at stay time" (lead = 0). If we trained on that alone, `days_until_checkin`
    would be a constant feature and the model could never learn a lead-time
    response. Instead, we emit three variants per row (0 / 7 / 30 days out),
    scaling the market aggregates *and* the label by the same per-property
    `lead_time_factor` computed from that row's tightness and tier. The
    model thus learns: when quoted market rises X% and my stay is N days
    out in a tight market, my optimal rate should also move.
    """
    operator_base_by_property = df.groupby("property_id")["rate"].median()
    tier_sensitivity = df["tier"].map(
        {name: COMPETITOR_TIERS[name].leadtime_sensitivity for name in COMPETITOR_TIERS}
    )

    variants: list[dict[str, np.ndarray]] = []
    labels: list[np.ndarray] = []
    for lead in _LEAD_VARIANTS:
        factors = np.array(
            [
                lead_time_factor(lead, float(t), float(s))
                for t, s in zip(df["tightness"], tier_sensitivity, strict=True)
            ],
            dtype=np.float32,
        )
        operator_base = df["property_id"].map(operator_base_by_property).to_numpy(
            dtype=np.float32
        )
        n = len(df)
        cols = {
            "day_of_week": df["dow"].to_numpy(),
            "month": df["month"].to_numpy(),
            "is_weekend": df["is_weekend"].to_numpy(),
            "days_until_checkin": np.full(n, lead, dtype=np.float32),
            "stay_length": np.ones(n),
            "comp_median": df["comp_median"].to_numpy() * factors,
            "comp_p25": df["comp_p25"].to_numpy() * factors,
            "comp_p75": df["comp_p75"].to_numpy() * factors,
            "comp_std": df["comp_std"].fillna(0.0).to_numpy() * factors,
            "comp_count": df["comp_count"].to_numpy(),
            "occupancy_proxy": df["occupancy_proxy"].to_numpy(),
            "rate_dispersion": df["rate_dispersion"].to_numpy(),
            "has_event": df["has_event"].to_numpy(),
            "event_magnitude": df["event_magnitude"].to_numpy(),
            "month_seasonality_index": df["month_seasonality_index"].to_numpy(),
            "yoy_trend": df["yoy_trend"].to_numpy(),
            "star_rating": df["star_rating"].to_numpy(),
            "room_capacity": np.full(n, 2.0),
            "base_rate": operator_base,
        }
        variants.append(cols)
        labels.append((df["rate"].to_numpy(dtype=np.float32)) * factors)

    X = np.column_stack(
        [
            np.concatenate([v[name] for v in variants])
            for name in FEATURE_NAMES
        ]
    ).astype(np.float32)
    y = np.concatenate(labels).astype(np.float32)
    return X, y


def train(save: bool = True, seed: int = 42) -> dict:
    logger.info("Generating synthetic training history...")
    df = generate_full_history(seed=seed)
    X, y = _history_to_training_matrix(df)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=seed
    )

    logger.info("Fitting XGBoost (n=%d features, %d train rows)...", X.shape[1], len(X_train))
    model = XGBRegressor(
        n_estimators=600,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        random_state=seed,
        tree_method="hist",
        early_stopping_rounds=30,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    preds = model.predict(X_val)
    rmse = float(np.sqrt(mean_squared_error(y_val, preds)))
    mape = float(mean_absolute_percentage_error(y_val, preds))
    mean_rate = float(y_val.mean())

    importances = dict(
        sorted(
            zip(FEATURE_NAMES, model.feature_importances_.tolist(), strict=True),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )

    metrics = {
        "rmse": rmse,
        "rmse_pct_of_mean": rmse / mean_rate,
        "mape": mape,
        "mean_val_rate": mean_rate,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "trained_at": datetime.now(UTC).isoformat(),
        "feature_importances": importances,
    }

    if save:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        with MODEL_PATH.open("wb") as f:
            pickle.dump(model, f)
        FEATURES_PATH.write_text(json.dumps(FEATURE_NAMES, indent=2))
        METRICS_PATH.write_text(json.dumps(metrics, indent=2))
        logger.info("Saved model → %s  (RMSE=%.2f, MAPE=%.3f)", MODEL_PATH, rmse, mape)

    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    metrics = train()
    print(json.dumps({k: v for k, v in metrics.items() if k != "feature_importances"}, indent=2))
    print("\nTop 8 features by importance:")
    for name, imp in list(metrics["feature_importances"].items())[:8]:
        print(f"  {name:30s} {imp:.4f}")
