from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from features.engineering import FEATURE_NAMES
from model.train import FEATURES_PATH, METRICS_PATH, MODEL_PATH


@dataclass
class PriceRecommendation:
    rate: float
    lo: float
    hi: float
    top_features: list[tuple[str, float]]  # (feature_name, contribution-to-prediction)


class ModelNotLoadedError(RuntimeError):
    pass


_model = None
_feature_names: list[str] | None = None
_metrics: dict | None = None


def is_loaded() -> bool:
    return _model is not None


def load() -> None:
    global _model, _feature_names, _metrics
    if not MODEL_PATH.exists():
        raise ModelNotLoadedError(f"No model artifact at {MODEL_PATH}. Run train() first.")
    with MODEL_PATH.open("rb") as f:
        _model = pickle.load(f)
    _feature_names = json.loads(Path(FEATURES_PATH).read_text())
    _metrics = json.loads(Path(METRICS_PATH).read_text()) if METRICS_PATH.exists() else {}
    if _feature_names != FEATURE_NAMES:
        raise RuntimeError(
            "Feature name drift between training artifact and current code. Retrain."
        )


def metrics() -> dict:
    return _metrics or {}


def predict_batch(features: np.ndarray) -> np.ndarray:
    """Vectorized prediction — used by offline evaluation / benchmarks."""
    if _model is None:
        raise ModelNotLoadedError("Model not loaded. Call load() at startup.")
    if features.ndim == 1:
        features = features.reshape(1, -1)
    return _model.predict(features.astype(np.float32))


def predict(features: np.ndarray) -> PriceRecommendation:
    if _model is None:
        raise ModelNotLoadedError("Model not loaded. Call load() at startup.")

    x = features.reshape(1, -1).astype(np.float32)

    # Per-tree predictions → quantile CI.
    n_trees = _model.get_booster().num_boosted_rounds()
    step = max(n_trees // 20, 1)
    tree_preds = np.array(
        [
            float(_model.predict(x, iteration_range=(0, min(i + step, n_trees)))[0])
            for i in range(0, n_trees, step)
        ]
    )
    point = float(_model.predict(x)[0])
    lo = float(np.quantile(tree_preds, 0.15))
    hi = float(np.quantile(tree_preds, 0.85))
    # Ensure ordering: CI straddles point estimate even on flat boosting traces.
    lo = min(lo, point * 0.95)
    hi = max(hi, point * 1.05)

    # Feature contributions via SHAP-style tree output for a single row.
    booster = _model.get_booster()
    import xgboost as xgb

    dmat = xgb.DMatrix(x, feature_names=FEATURE_NAMES)
    contribs = booster.predict(dmat, pred_contribs=True)[0][:-1]  # last col = bias
    ranked = sorted(
        zip(FEATURE_NAMES, contribs.tolist(), strict=True),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )
    top = [(name, round(float(c), 2)) for name, c in ranked[:5]]

    return PriceRecommendation(
        rate=round(point, 2), lo=round(lo, 2), hi=round(hi, 2), top_features=top
    )
