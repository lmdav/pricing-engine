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

from data.synthetic_generator import generate_full_history
from features.engineering import FEATURE_NAMES

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
FEATURES_PATH = ARTIFACTS_DIR / "feature_names.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


def _history_to_training_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Map the synthetic history DataFrame to (X, y) in FEATURE_NAMES order.

    Historical rows supply temporal, market, event, seasonality, and property
    columns directly. `days_until_checkin` defaults to 0 (the stay happens on
    that date), `stay_length` to 1, `yoy_trend` to 1.0, `room_capacity` to 2.
    """
    n = len(df)
    cols = {
        "day_of_week": df["dow"].to_numpy(),
        "month": df["month"].to_numpy(),
        "is_weekend": df["is_weekend"].to_numpy(),
        "days_until_checkin": np.zeros(n),
        "stay_length": np.ones(n),
        "comp_median": df["comp_median"].to_numpy(),
        "comp_p25": df["comp_p25"].to_numpy(),
        "comp_p75": df["comp_p75"].to_numpy(),
        "comp_std": df["comp_std"].fillna(0.0).to_numpy(),
        "comp_count": df["comp_count"].to_numpy(),
        "occupancy_proxy": df["occupancy_proxy"].to_numpy(),
        "rate_dispersion": df["rate_dispersion"].to_numpy(),
        "has_event": df["has_event"].to_numpy(),
        "event_magnitude": df["event_magnitude"].to_numpy(),
        "month_seasonality_index": df["month_seasonality_index"].to_numpy(),
        "yoy_trend": df["yoy_trend"].to_numpy(),
        "star_rating": df["star_rating"].to_numpy(),
        "room_capacity": np.full(n, 2.0),
        # Operator's own historical rate for the night. The label is the market-driven
        # realized_rate, so the model learns the *adjustment* from "what I would have
        # charged" to "what I should have charged" given the full market signal.
        "base_rate": df["rate"].to_numpy(),
    }
    X = np.column_stack([cols[name] for name in FEATURE_NAMES]).astype(np.float32)
    y = df["realized_rate"].to_numpy().astype(np.float32)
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
