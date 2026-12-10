"""Loading, cleaning and splitting the challenge files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import HOLDOUT_DAYS, LAG_CLIP, LAGS, ROW_KEY, TARGET, TARGET_CLIP, TEST_STOPS


def _find(data_dir: str | Path, pattern: str) -> Path:
    hits = sorted(Path(data_dir).glob(pattern))
    if not hits:
        raise FileNotFoundError(f"no file matching {pattern!r} in {data_dir} (see data/README.md)")
    return hits[0]


def load_train(data_dir: str | Path = "data") -> pd.DataFrame:
    """Training inputs joined with the target, exact duplicate rows removed."""
    x = pd.read_csv(_find(data_dir, "x_train*.csv"))
    y = pd.read_csv(_find(data_dir, "y_train*.csv"))
    df = x[["train", "gare", "date", "arret"] + LAGS].copy()
    df["date"] = pd.to_datetime(df["date"])
    df[TARGET] = y[TARGET].to_numpy()
    return df.drop_duplicates(subset=ROW_KEY).reset_index(drop=True)


def load_test(data_dir: str | Path = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test inputs (in file order) and the submission template."""
    x = pd.read_csv(_find(data_dir, "x_test*.csv"))
    sample = pd.read_csv(_find(data_dir, "y_sample*.csv"), index_col=0)
    df = x[["train", "gare", "date", "arret"] + LAGS].copy()
    df["date"] = pd.to_datetime(df["date"])
    return df, sample


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Clip the lags, add the clipped target ``y`` and the station + stop ``group``."""
    out = df.copy()
    out[LAGS] = out[LAGS].clip(*LAG_CLIP)
    if TARGET in out:
        out["y"] = out[TARGET].clip(*TARGET_CLIP)
    out["group"] = out["gare"].astype(str) + "_" + out["arret"].astype(str)
    out["testlike"] = out["arret"].isin(TEST_STOPS)
    return out


def time_split(df: pd.DataFrame, holdout_days: int = HOLDOUT_DAYS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by date: everything before the last ``holdout_days`` days, and those days."""
    days = np.sort(df["date"].unique())
    cutoff = days[len(days) - holdout_days]
    fit = df[df["date"] < cutoff].reset_index(drop=True)
    hold = df[df["date"] >= cutoff].reset_index(drop=True)
    return fit, hold


def write_submission(sample: pd.DataFrame, pred: np.ndarray, path: str | Path) -> Path:
    """Write predictions in the format of the sample file (unnamed index column + integer ``p0q0``)."""
    out = sample.copy()
    out[TARGET] = np.asarray(pred).round().astype(int)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path)
    return path
