"""Scoring.  The challenge metric is the mean absolute error on whole minutes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TARGET


def mae(pred, truth) -> float:
    return float(np.mean(np.abs(np.asarray(pred, dtype=float) - np.asarray(truth, dtype=float))))


def score(hold: pd.DataFrame, pred, label: str = "") -> dict:
    """MAE of rounded predictions on all holdout rows and on the test-like rows."""
    p = np.round(np.asarray(pred, dtype=float))
    tl = hold["testlike"].to_numpy()
    truth = hold[TARGET].to_numpy()
    return {"model": label, "mae_all": round(mae(p, truth), 4), "mae_testlike": round(mae(p[tl], truth[tl]), 4)}


def report(rows: list[dict]) -> pd.DataFrame:
    """A results table with the gain of each row over the row before it."""
    out = pd.DataFrame(rows)
    out["gain"] = (out["mae_testlike"].shift(1) - out["mae_testlike"]).round(4)
    return out
