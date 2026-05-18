"""
Statistical utilities used across screening, diagnostics, and models.

Consolidates duplicate implementations that previously lived independently in screener.py and diagnostics.py.
"""

import numpy as np
import pandas as pd
from statsmodels.api import OLS, add_constant
from statsmodels.tsa.stattools import adfuller


def half_life(spread: pd.Series) -> float:
    """
    Estimate the half-life of mean reversion via an OLS approx.
    of the Ornstein-Uhlenbeck process:

            dS_t = lambda * S_{t-1} * dt + dW_t
    
    Half-life = -ln(2) / lambda

    Returns np.inf if the spread is non-mean-reverting (lambda >= 0).

    Parameters
    ----------
    spread : pd.Series - stationary spread series

    Returns
    -------
    float - half-life in the same units as the spread's time index
    """
    s = spread.dropna()
    lagged = s.shift(1).dropna()
    delta = s.diff().dropna()
    lagged = lagged.loc[delta.index]

    model = OLS(delta, add_constant(lagged)).fit()
    lambda_ = model.params.iloc[1]

    if lambda_ >= 0:
        return np.inf
    
    return -np.log(2) / lambda_

def adf_test(spread: pd.Series) -> dict:
    """
    Augmented Dickey-Fuller test for stationarity.

    Returns
    -------
    dict with keys: adf_statistic, p_value, n_lags, n_obs,
                    critical_values, stationary (bool)
    """
    result = adfuller(spread.dropna())
    return {
        "adf_statistic": result[0],
        "p_value": result[1],
        "n_lags": result[2],
        "n_obs": result[3],
        "critical_values": result[4],
        "stationary": result[1] < 0.05
    }

def zscore_normalize(series: pd.Series) -> pd.Series:
    """
    Cross-sectional z-score normalization.
    Returns a Series with mean=0, std=1, clipped to [-3, 3].
    Used for ranking score components to ensure comparable scales.
    """
    mean = series.mean()
    std = series.std()

    if std == 0:
        return pd.Series(np.zeros(len(series)), index=series.index)

    return ((series - mean) / std).clip(-3, 3)