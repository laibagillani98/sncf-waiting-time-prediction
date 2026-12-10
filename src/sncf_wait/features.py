"""Feature engineering.

Every row of the data describes one train at one stop and carries six lags.
The functions here widen that row with information that is also available in
the test file, in four layers:

1. ``add_neighbour_rows``  other rows of the SAME train (6, 12, 18, 24 stops
                           earlier and later) and a few helpers built on them
2. ``add_day_context``     what other trains showed at the same station, in
                           the same station + stop group and on the whole
                           network on the same day (leave-one-out)
3. ``add_chain_features``  candidates for the missing "previous train" value,
                           found by matching lag patterns between rows
4. ``add_encodings``       the usual value of the group and of the station,
                           learned from the fitting rows only

``build_features`` runs layers 1 to 3.  Layer 4 depends on which rows are used
for fitting, so it is applied separately.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import LAGS, MIN_GROUP_ROWS, NEIGHBOUR_OFFSETS, STATION_LAGS, TRAIN_KEY

# ----------------------------------------------------------------------------
# Feature sets, from the plain row to the full context model
# ----------------------------------------------------------------------------
def _prefix(offset: int) -> str:
    return f"{'m' if offset < 0 else 'p'}{abs(offset)}_"


def _neighbour_cols(offsets) -> list[str]:
    return [_prefix(o) + lag for o in offsets for lag in LAGS]


_SHARES = [f"c{i}" for i in range(5)]            # share of lag values equal to -2, -1, 0, 1, 2

BASE = LAGS + ["arret", "gare_id", "gmean", "smean"]                      # 10
EARLIER = _neighbour_cols([-6, -12])                                      # 12
LATER = _neighbour_cols([6, 12])                                          # 12
DAY = ["sd_mean", "sd_cnt", "day_mean"]                                   #  3
FAR = _neighbour_cols([-18, -24, 18, 24]) + [
    "n_before", "n_after", "mid_est", "after_mean", "slope", "gmed", "gN"]  # 31
SHARE = ([f"sd_sh_{c}" for c in _SHARES] + ["gd_cnt", "gd_mean", "gd_p2mean"]
         + [f"gd_sh_{c}" for c in _SHARES] + ["day_n"])                   # 14
CHAIN = ["w_n", "w_mean", "w_sh0", "w_shm1", "w_shp1", "w_shlo", "w_shhi",
         "y_n", "y_mean", "y_nval", "c_n", "c_mean", "c_nval", "c_sh0"]   # 14

FEATURE_SETS = {
    "base": BASE,
    "earlier": BASE + EARLIER,
    "later": BASE + EARLIER + LATER,
    "day": BASE + EARLIER + LATER + DAY,
    "context": BASE + EARLIER + LATER + DAY + FAR + SHARE + CHAIN,       # 96
}


# ----------------------------------------------------------------------------
# Layer 1: other rows of the same train
# ----------------------------------------------------------------------------
def add_neighbour_rows(d: pd.DataFrame, offsets=NEIGHBOUR_OFFSETS) -> pd.DataFrame:
    """Copy in the six lags of the same train's row ``offset`` stops away.

    A column such as ``m6_p2q0`` is the ``p2q0`` of the row 6 stops earlier and
    ``p6_p2q0`` the one 6 stops later; it is empty when the train has no such row.
    The later rows are the useful ones: their own-train lags look back at stops
    that lie just after the stop being predicted.
    """
    for o in offsets:
        other = d[TRAIN_KEY + LAGS].copy()
        other["arret"] = other["arret"] - o
        other = other.rename(columns={lag: _prefix(o) + lag for lag in LAGS})
        other = other.drop_duplicates(subset=TRAIN_KEY)
        d = d.merge(other, on=TRAIN_KEY, how="left")

    before = [f"m{k}_p2q0" for k in (6, 12, 18, 24) if f"m{k}_p2q0" in d]
    after = [f"p{k}_p2q0" for k in (6, 12, 18, 24) if f"p{k}_p2q0" in d]
    d["n_before"] = d[before].notna().sum(axis=1)
    d["n_after"] = d[after].notna().sum(axis=1)
    if "p6_p4q0" in d:
        d["mid_est"] = (d["p2q0"] + d["p6_p4q0"]) / 2          # 2 stops before and 2 stops after
        d["after_mean"] = (d["p6_p4q0"] + d["p6_p3q0"] + d["p6_p2q0"]) / 3
        d["slope"] = d["p6_p4q0"] - d["p2q0"]
    return d


# ----------------------------------------------------------------------------
# Layer 2: the same station, group and network on the same day
# ----------------------------------------------------------------------------
def add_day_context(d: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-out summaries of the other rows of the same day.

    Only lags are summarised, never the target, so the same code runs on the
    test file.  ``own`` is the mean of a row's three station lags.
    """
    d["own"] = d[STATION_LAGS].mean(axis=1)
    for i, v in enumerate(range(-2, 3)):
        d[f"c{i}"] = sum((d[lag] == v).astype(int) for lag in STATION_LAGS)
    tl = d["testlike"].to_numpy()

    # station-day, over the rows at test stop numbers
    sd = (d[tl].groupby(["date", "gare"])[["own"] + _SHARES].agg(["sum"]).droplevel(1, axis=1)
          .add_prefix("S_").join(d[tl].groupby(["date", "gare"]).size().rename("sd_n")).reset_index())
    d = d.merge(sd, on=["date", "gare"], how="left")
    d["sd_n"] = d["sd_n"].fillna(0)
    d["sd_cnt"] = d["sd_n"] - tl
    has = d["sd_cnt"] > 0
    d["sd_mean"] = np.where(has, (d["S_own"] - np.where(tl, d["own"], 0)) / d["sd_cnt"].where(has), np.nan)
    for c in _SHARES:
        d[f"sd_sh_{c}"] = np.where(has, (d[f"S_{c}"] - np.where(tl, d[c], 0)) / (3 * d["sd_cnt"].where(has)), np.nan)

    # group-day, over all rows of the station + stop group
    grp = d.groupby(["date", "group"])
    gd = (grp[["own", "p2q0"] + _SHARES].sum().add_prefix("G_").join(grp.size().rename("gd_n")).reset_index())
    d = d.merge(gd, on=["date", "group"], how="left")
    d["gd_cnt"] = d["gd_n"] - 1
    has = d["gd_cnt"] > 0
    d["gd_mean"] = np.where(has, (d["G_own"] - d["own"]) / d["gd_cnt"].where(has), np.nan)
    d["gd_p2mean"] = np.where(has, (d["G_p2q0"] - d["p2q0"]) / d["gd_cnt"].where(has), np.nan)
    for c in _SHARES:
        d[f"gd_sh_{c}"] = np.where(has, (d[f"G_{c}"] - d[c]) / (3 * d["gd_cnt"].where(has)), np.nan)

    # the whole network on that day
    day = d[tl].assign(all_lags=d.loc[tl, LAGS].mean(axis=1)).groupby("date")["all_lags"].agg(
        day_mean="mean", day_n="size").reset_index()
    d = d.merge(day, on="date", how="left")
    return d.drop(columns=[c for c in d.columns if c.startswith(("S_", "G_"))] + ["sd_n", "gd_n"])


# ----------------------------------------------------------------------------
# Layer 3: chain matching between rows of the same station and day
# ----------------------------------------------------------------------------
def add_chain_features(d: pd.DataFrame) -> pd.DataFrame:
    """Candidates for the value of the train just before this one.

    The station lags of consecutive trains overlap: if train Z ran two trains
    after train X, then ``Z.p0q4 == X.p0q2``, and ``Z.p0q2`` is the target of
    the train between them.  The matches are ambiguous (values repeat a lot),
    so the features describe the set of candidates, not one answer.

    w_*  rows Z of the same station-day with ``Z.p0q4 == my p0q2``
    y_*  rows Y that look like the next train: ``(Y.p0q4, Y.p0q3) == (my p0q3, my p0q2)``
    c_*  a Y followed by a Z that agrees with it
    """
    d = d.reset_index(drop=True)
    d["rid"] = np.arange(len(d))
    s = d.loc[d["testlike"], ["date", "gare", "rid", "p0q2", "p0q3", "p0q4"]].rename(
        columns={"rid": "zrid", "p0q2": "q2", "p0q3": "q3", "p0q4": "q4"})

    w = d[["date", "gare", "rid", "p0q2"]].rename(columns={"p0q2": "k"}).merge(
        s[["date", "gare", "q4", "q2", "zrid"]].rename(columns={"q4": "k", "q2": "cand"}), on=["date", "gare", "k"])
    w = w[w["rid"] != w["zrid"]]
    wa = w.assign(sh0=w["cand"] == 0, shm1=w["cand"] == -1, shp1=w["cand"] == 1,
                  shlo=w["cand"] <= -2, shhi=w["cand"] >= 2).groupby("rid").agg(
        w_n=("cand", "size"), w_mean=("cand", "mean"), w_sh0=("sh0", "mean"), w_shm1=("shm1", "mean"),
        w_shp1=("shp1", "mean"), w_shlo=("shlo", "mean"), w_shhi=("shhi", "mean"))

    xy = d[["date", "gare", "rid", "p0q3", "p0q2"]].rename(columns={"p0q3": "a", "p0q2": "b"}).merge(
        s.rename(columns={"q4": "a", "q3": "b", "q2": "yq2", "zrid": "yrid"}), on=["date", "gare", "a", "b"])
    xy = xy[xy["rid"] != xy["yrid"]]
    ya = xy.groupby("rid").agg(y_n=("yq2", "size"), y_mean=("yq2", "mean"), y_nval=("yq2", "nunique"))

    cz = xy[["date", "gare", "rid", "yrid", "b", "yq2"]].rename(columns={"b": "k"}).merge(
        s.rename(columns={"q4": "k", "q3": "yq2", "q2": "cand"}), on=["date", "gare", "k", "yq2"])
    cz = cz[(cz["zrid"] != cz["rid"]) & (cz["zrid"] != cz["yrid"])]
    ca = cz.assign(sh0=cz["cand"] == 0).groupby("rid").agg(
        c_n=("cand", "size"), c_mean=("cand", "mean"), c_nval=("cand", "nunique"), c_sh0=("sh0", "mean"))

    d = d.join(wa, on="rid").join(ya, on="rid").join(ca, on="rid")
    d[["w_n", "y_n", "c_n"]] = d[["w_n", "y_n", "c_n"]].fillna(0)
    return d.drop(columns="rid")


def build_features(d: pd.DataFrame, stations) -> pd.DataFrame:
    """Layers 1 to 3 for a prepared table (training rows or the test file).

    ``stations`` is the sorted list of station codes of the training data; it
    fixes the integer code of each station.
    """
    d = d.copy()
    d["gare_id"] = pd.Categorical(d["gare"], categories=list(stations)).codes
    d = add_neighbour_rows(d)
    d = add_day_context(d)
    d = add_chain_features(d)
    return d


# ----------------------------------------------------------------------------
# Layer 4: target encodings, from the fitting rows only
# ----------------------------------------------------------------------------
def add_encodings(fit: pd.DataFrame, new: pd.DataFrame, min_rows: int = MIN_GROUP_ROWS) -> pd.DataFrame:
    """Usual value of the group (``gmean``, ``gmed``, size ``gN``) and station (``smean``).

    Groups with fewer than ``min_rows`` fitting rows, and groups never seen,
    take the values of their station; an unseen station takes the overall values.
    Row order of ``new`` is kept.
    """
    gs = fit.groupby("group")["y"].agg(gN="size", gmean="mean", gmed="median").reset_index()
    ss = fit.groupby("gare")["y"].agg(smean="mean", smed="median").reset_index()
    out = new.drop(columns=["gN", "gmean", "gmed", "smean", "smed"], errors="ignore")
    out = out.merge(gs, on="group", how="left").merge(ss, on="gare", how="left")
    out["smean"] = out["smean"].fillna(fit["y"].mean())
    out["smed"] = out["smed"].fillna(fit["y"].median())
    out["gN"] = out["gN"].fillna(0)
    small = out["gN"] < min_rows
    out.loc[small, "gmean"] = out.loc[small, "smean"]
    out.loc[small, "gmed"] = out.loc[small, "smed"]
    out.index = new.index
    return out
