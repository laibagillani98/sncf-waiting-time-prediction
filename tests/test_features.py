"""Checks on a tiny hand-made table, so they run in a second without the data."""

import numpy as np
import pandas as pd

from sncf_wait import data, features, forest
from sncf_wait.config import LAGS


def toy(n_trains=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_trains):
        day = pd.Timestamp("2023-04-03") + pd.Timedelta(days=t % 4)
        for stop, station in ((6, "AAA"), (12, "BBB"), (18, "CCC")):
            rows.append([f"T{t}", station, day, stop, *rng.integers(-2, 3, 6), rng.integers(-2, 3)])
    return data.prepare(pd.DataFrame(rows, columns=["train", "gare", "date", "arret", *LAGS, "p0q0"]))


def test_neighbour_rows_point_at_the_right_stop():
    d = features.add_neighbour_rows(toy())
    mid = d[d["arret"] == 12].set_index(["date", "train"])
    first = d[d["arret"] == 6].set_index(["date", "train"])
    last = d[d["arret"] == 18].set_index(["date", "train"])
    assert (mid["m6_p2q0"] == first["p2q0"].reindex(mid.index)).all()
    assert (mid["p6_p4q0"] == last["p4q0"].reindex(mid.index)).all()
    assert mid["m12_p2q0"].isna().all() and (mid["n_before"] == 1).all() and (mid["n_after"] == 1).all()


def test_build_features_keeps_rows_and_makes_every_feature():
    d = toy()
    out = features.build_features(d, sorted(d["gare"].unique()))
    out = features.add_encodings(out, out)
    assert len(out) == len(d)
    assert (out[["date", "train", "gare"]].to_numpy() == d[["date", "train", "gare"]].to_numpy()).all()
    assert not set(features.FEATURE_SETS["context"]) - set(out.columns)
    assert len(features.FEATURE_SETS["context"]) == 96


def test_station_day_mean_leaves_the_row_out():
    d = toy()
    out = features.build_features(d, sorted(d["gare"].unique()))
    row = out[out["testlike"]].iloc[0]
    others = out[(out["date"] == row["date"]) & (out["gare"] == row["gare"]) & out["testlike"]]
    others = others[others["train"] != row["train"]]
    assert np.isclose(row["sd_mean"], others[["p0q2", "p0q3", "p0q4"]].mean(axis=1).mean())


def test_small_groups_fall_back_to_the_station():
    d = toy()
    out = features.add_encodings(d, d, min_rows=10**6)
    assert (out["gmean"] == out["smean"]).all()


def test_time_split_does_not_mix_days():
    fit, hold = data.time_split(toy(), holdout_days=1)
    assert fit["date"].max() < hold["date"].min()


def test_median_class_is_the_median_of_the_predicted_distribution():
    class Fake:
        classes_ = np.array([-1, 0, 1])

        def predict_proba(self, X):
            return np.array([[0.5, 0.3, 0.2], [0.2, 0.2, 0.6], [0.1, 0.5, 0.4]])

    assert list(forest.median_class(Fake(), None)) == [-1, 1, 0]
