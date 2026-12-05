"""Rainfall duration maxima and Gumbel frequency analysis used by the study."""

import numpy as np
import pandas as pd
from scipy import stats


def maximum_rainfall(series, durations):
    """Largest moving-window total (mm) for each duration (integer hours)."""
    series = np.asarray(series)
    durations = np.asarray(durations)
    if series.ndim != 1 or not np.isfinite(series).all():
        raise ValueError("Rainfall must be a finite one-dimensional hourly series.")
    if (
        np.any(durations < 1)
        or np.any(durations > len(series))
        or np.any(durations != durations.astype(int))
    ):
        raise ValueError("Durations must be whole hours from 1 to the series length.")
    return np.array(
        [np.convolve(series, np.ones(int(d)), "valid").max() for d in durations]
    )


def fit_idf(hourly, years, durations, return_periods):
    """Fit Gumbel annual-season maxima and use F=exp(-1/T) for IDF levels.

    The study supplies equal-length May-October seasons, concatenated in year
    order. These seasonal maxima are used as the annual maxima in this archive.
    Returns annual maxima (mm), fitted (location, scale), and intensities (mm/h).
    """
    years, durations = list(years), np.asarray(durations)
    hourly = np.asarray(hourly).ravel()
    if len(hourly) % len(years):
        raise ValueError("The rainfall record must contain equal-length seasons.")
    seasons = hourly.reshape(len(years), -1)
    annual = pd.DataFrame(
        [maximum_rainfall(s, durations) for s in seasons],
        index=years,
        columns=durations,
    )
    fits = {d: stats.gumbel_r.fit(annual[d]) for d in durations}
    idf = pd.DataFrame(
        {
            T: [stats.gumbel_r.ppf(np.exp(-1 / T), *fits[d]) / d for d in durations]
            for T in return_periods
        },
        index=pd.Index(durations, name="duration (h)"),
    )
    return annual, fits, idf


def recurrence_interval(depth, location, scale):
    """Average recurrence interval T=-1/log(F), in years, for a Gumbel fit."""
    return -1 / np.log(stats.gumbel_r.cdf(depth, location, scale))


def sample_historical_events(
    hourly, count=10_000, duration=25, minimum_mm=80.0, seed=0
):
    """Sample qualifying historical windows with replacement.

    Return a table with one run per row, ready to write as ensemble/rainfall.csv.
    The duration counts hourly samples, including the archived hour-zero sample.
    A new draw has its own run IDs and needs corresponding depth simulations.
    """
    hourly = np.asarray(hourly, dtype=float)
    if hourly.ndim != 1 or not np.isfinite(hourly).all() or (hourly < 0).any():
        raise ValueError("Provide a finite, nonnegative hourly rainfall vector.")
    if not 1 <= duration <= len(hourly) or count < 1 or minimum_mm < 0:
        raise ValueError("Check the sample count, duration, and minimum rainfall.")
    windows = np.lib.stride_tricks.sliding_window_view(hourly, duration)
    eligible = np.flatnonzero(windows.sum(axis=1) >= minimum_mm)
    if not len(eligible):
        raise ValueError("No historical window meets the rainfall threshold.")
    selected = np.random.default_rng(seed).choice(eligible, size=count, replace=True)
    return pd.DataFrame(
        windows[selected],
        columns=[f"h{i}" for i in range(duration)],
        index=pd.RangeIndex(1, count + 1, name="run"),
    )
