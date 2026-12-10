"""The two reference points every model has to beat."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import add_encodings


def always_zero(new: pd.DataFrame) -> np.ndarray:
    """Predict "exactly on plan" for every row."""
    return np.zeros(len(new))


def median_table(fit: pd.DataFrame, new: pd.DataFrame) -> np.ndarray:
    """Median of the station + stop group; the station is used for groups under 30 rows.

    The median, not the mean, is the best constant under absolute error.
    """
    return add_encodings(fit, new)["gmed"].round().to_numpy()
