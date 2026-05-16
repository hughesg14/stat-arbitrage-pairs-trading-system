import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

class SpreadDiagnostics:

    def adf_test(self, spread: pd.Series):
        """
        Perform the Augmented Dickey-Fuller test for stationarity.
        """

        result = adfuller(spread.dropna())

        return {
            "adf_statistic": result[0],
            "p_value": result[1],
            "n_lags": result[2],
            "n_obs": result[3],
            "critical_values": result[4],
            "stationary": "Stationary" if result[1] < 0.05 else "Non-Stationary"
        }
    
    def half_life(self, spread: pd.Series):
        """
        Estimate mean reversion speed via OU approx..
        """

        s = spread.dropna()
        lagged = s.shift(1).dropna()
        delta = (s - lagged).dropna()

        lagged = lagged.loc[delta.index]

        beta = np.polyfit(lagged, delta, 1)[0]

        if beta >=0:
            return np.inf  # Non-mean reverting
        
        half_life = -np.log(2) / beta

        return half_life

    def rolling_beta(self, y:pd.Series, x: pd.Series, window: int = 60):

        betas = []

        for i in range(window, len(y)):
            y_slice = y.iloc[i-window:i]
            x_slice = x.iloc[i-window:i]
            beta = np.polyfit(x_slice, y_slice, 1)[0]
            betas.append(beta)

        return pd.Series(betas, index=y.index[window:])