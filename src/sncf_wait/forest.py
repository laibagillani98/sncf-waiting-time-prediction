"""Random forest that predicts the median class.

A regression forest averages, and the average is the wrong target under
absolute error.  Here the forest is a classifier over the whole-minute values;
its class probabilities are accumulated and the first value at which they
reach 50 % (the median of the predicted distribution) is returned.

Groups (station + stop number) with enough rows get their own forest on the
six lags.  All other rows are served by one global forest that also sees the
stop number and the station.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .config import BIG_GROUP_ROWS, LAGS


def median_class(clf: RandomForestClassifier, X: pd.DataFrame) -> np.ndarray:
    """First class at which the cumulative predicted probability reaches 0.5."""
    cum = np.cumsum(clf.predict_proba(X), axis=1)
    return clf.classes_[np.argmax(cum >= 0.5 - 1e-9, axis=1)]


def fit_predict(fit: pd.DataFrame, new: pd.DataFrame, *, big_group_rows: int = BIG_GROUP_ROWS,
                trees: int = 200, global_trees: int = 100, seed: int = 1, n_jobs: int = -1) -> np.ndarray:
    """Per-group forests for big groups, one global forest for the rest."""
    pred = np.full(len(new), np.nan)
    pos = pd.Series(np.arange(len(new)), index=new.index)

    sizes = fit.groupby("group").size()
    big = set(sizes[sizes >= big_group_rows].index)
    fit_groups = dict(tuple(fit[fit["group"].isin(big)].groupby("group")))
    for name, rows in new[new["group"].isin(big)].groupby("group"):
        f = fit_groups[name]
        clf = RandomForestClassifier(n_estimators=trees, min_samples_leaf=10, random_state=seed, n_jobs=n_jobs)
        clf.fit(f[LAGS], f["y"].astype(int))
        pred[pos[rows.index]] = median_class(clf, rows[LAGS])

    rest = np.isnan(pred)
    if rest.any():
        cols = LAGS + ["arret", "gare_id"]
        small = fit[~fit["group"].isin(big)]
        clf = RandomForestClassifier(n_estimators=global_trees, min_samples_leaf=50, random_state=seed, n_jobs=n_jobs)
        clf.fit(small[cols], small["y"].astype(int))
        pred[rest] = median_class(clf, new.loc[rest, cols])
    return pred
