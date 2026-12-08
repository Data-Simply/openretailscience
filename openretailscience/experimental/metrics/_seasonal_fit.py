"""Robust trend + Fourier-seasonality fit on a group's weekly series, shared by the seasonal metric families.

The week index counts calendar weeks from the group's first week, so the 52-week cycle is anchored there.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

if TYPE_CHECKING:
    import pandas as pd

DAYS_PER_WEEK = 7
WEEKS_PER_YEAR = 52
MIN_WEEKS_FOR_FIT = 2
MIN_WEEKS_FOR_TREND = 4
# Harmonics are fitted only when there are at least as many fit weeks as coefficients: intercept and slope, then a
# sin/cos pair per harmonic.
TREND_COEFFICIENTS = 2
COEFFICIENTS_PER_HARMONIC = 2
DEFAULT_HARMONICS = 3
HUBER_MAX_ITER = 500
WEEK_UNIT = "W"
WEEK_COL = "__orsm_week__"
SPEND_COL = "__orsm_spend__"


def _design_matrix(trend_index: np.ndarray, season_index: np.ndarray, n_harmonics: int) -> np.ndarray:
    """Builds the trend column from ``trend_index``, then a sin/cos pair per 52-week harmonic from ``season_index``."""
    features = [trend_index.astype(float)]
    for k in range(1, n_harmonics + 1):
        angle = 2.0 * np.pi * k * season_index / WEEKS_PER_YEAR
        features.append(np.sin(angle))
        features.append(np.cos(angle))
    return np.column_stack(features)


def week_positions(weeks: pd.Series) -> np.ndarray:
    """Counts each week's calendar weeks from the first week in ``weeks``, as a 0-based float index."""
    return ((weeks - weeks.min()).dt.days // DAYS_PER_WEEK).to_numpy(dtype="float64")


def predict_baseline(
    week_index: np.ndarray,
    actual: np.ndarray,
    n_harmonics: int,
    fit_mask: np.ndarray,
    *,
    fallback_to_mean: bool,
) -> np.ndarray:
    """Fits on the masked weeks and predicts a non-negative baseline for every week.

    Args:
        week_index (np.ndarray): 0-based calendar week positions for all weeks.
        actual (np.ndarray): Weekly values for all weeks.
        n_harmonics (int): Fourier harmonics of the 52-week cycle.
        fit_mask (np.ndarray): Boolean mask of the weeks the model is fitted on.
        fallback_to_mean (bool): With fewer than ``MIN_WEEKS_FOR_FIT`` fit weeks, True returns the mean of the fit
            weeks for every week and False returns NaN. No fit weeks at all always gives NaN.

    Returns:
        np.ndarray: The baseline for every week. Fewer than ``MIN_WEEKS_FOR_TREND`` fit weeks give their mean; fewer
        fit weeks than coefficients drop the harmonics. Weeks outside the fit weeks' range take the trend at the
        nearest fit week, so it is never extrapolated.
    """
    fit_index = week_index[fit_mask]
    fit_actual = actual[fit_mask]

    if len(fit_actual) == 0:
        return np.full(len(actual), np.nan)
    if len(fit_actual) < MIN_WEEKS_FOR_FIT:
        fill = max(float(fit_actual.mean()), 0.0) if fallback_to_mean else np.nan
        return np.full(len(actual), fill)

    mean_fallback = np.full(len(actual), max(float(fit_actual.mean()), 0.0))
    if len(fit_actual) < MIN_WEEKS_FOR_TREND or np.ptp(fit_actual) == 0:
        return mean_fallback

    if len(fit_actual) < TREND_COEFFICIENTS + COEFFICIENTS_PER_HARMONIC * n_harmonics:
        n_harmonics = 0
    # The Huber loss keeps promotional spikes in the residual instead of pulling the baseline toward them.
    # The regressor's L2 penalty grows with the size of the target, so unscaled, larger sales would get a flatter fit.
    target_scale = fit_actual.std()
    model = make_pipeline(StandardScaler(), HuberRegressor(max_iter=HUBER_MAX_ITER))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(_design_matrix(fit_index, fit_index, n_harmonics), fit_actual / target_scale)
    except ValueError:
        return mean_fallback
    held_trend = np.clip(week_index, fit_index.min(), fit_index.max())
    return np.clip(model.predict(_design_matrix(held_trend, week_index, n_harmonics)) * target_scale, 0.0, None)


def nullif_zero(values: pd.Series | np.ndarray | float) -> np.ndarray:
    """Replaces zeros with NaN so a zero denominator gives NaN, as SQL ``NULLIF(x, 0)`` does."""
    return np.where(values == 0, np.nan, values)


def group_frames(frame: pd.DataFrame, group_cols: list[str]) -> list[pd.DataFrame]:
    """Splits a weekly frame into one frame per group, in sorted group order with NULL groups kept and last.

    Args:
        frame (pd.DataFrame): The weekly frame.
        group_cols (list[str]): Grouping columns; empty means one group for the whole frame.

    Returns:
        list[pd.DataFrame]: One frame per group; none when ``frame`` is empty.
    """
    if len(frame) == 0:
        return []
    if len(group_cols) == 0:
        return [frame]
    return [sub for _key, sub in frame.groupby(group_cols, dropna=False, sort=True)]
