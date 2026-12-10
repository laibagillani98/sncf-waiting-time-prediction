"""Gradient boosting with an absolute-error objective (LightGBM).

One model for all stations.  The objective is the challenge metric itself, so
the model learns a conditional median; its output is rounded to whole minutes.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import LGB_TUNED, LGB_TUNED_ROUNDS, TEST_STOP_WEIGHT, TEST_STOPS


def row_weights(d: pd.DataFrame, test_stop_weight: float = TEST_STOP_WEIGHT) -> np.ndarray:
    """Rows at the stop numbers of the test file count more during fitting."""
    return np.where(d["arret"].isin(TEST_STOPS), test_stop_weight, 1.0)


def fit_predict(fit: pd.DataFrame, new: pd.DataFrame, features: list[str], *, params: dict | None = None,
                rounds: int = LGB_TUNED_ROUNDS, seeds=(1,), weight: np.ndarray | None = None,
                n_jobs: int = 0) -> np.ndarray:
    """Fit on ``fit`` and return raw (unrounded) predictions for ``new``.

    With several ``seeds`` the models are averaged before rounding.
    """
    params = dict(LGB_TUNED if params is None else params)
    cats = [c for c in ("gare_id",) if c in features]
    train_set = lgb.Dataset(fit[features], label=fit["y"], weight=weight, categorical_feature=cats,
                            free_raw_data=False)
    pred = np.zeros(len(new))
    for seed in seeds:
        model = lgb.train({**params, "seed": seed, "num_threads": n_jobs}, train_set, num_boost_round=rounds)
        pred += model.predict(new[features])
    return pred / len(seeds)


def importance(fit: pd.DataFrame, features: list[str], *, params: dict | None = None, rounds: int = 300,
               weight: np.ndarray | None = None) -> pd.Series:
    """Share of the total split gain per feature, largest first."""
    params = dict(LGB_TUNED if params is None else params)
    cats = [c for c in ("gare_id",) if c in features]
    model = lgb.train({**params, "seed": 1}, lgb.Dataset(fit[features], label=fit["y"], weight=weight,
                                                       categorical_feature=cats), num_boost_round=rounds)
    gain = pd.Series(model.feature_importance("gain"), index=features)
    return (gain / gain.sum()).sort_values(ascending=False)
