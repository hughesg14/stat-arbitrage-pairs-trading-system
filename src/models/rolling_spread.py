import numpy as np
import pandas as pd

class RollingSpreadModel:

    def __init__(self, window: int = 60):
        self.window = window

    def _rolling_ols(self, x: pd.Series, y: pd.Series):
        """
        Compute rolling OOLS of y ~ x w/ intercept.

        Returns two Series (beta, intercept) aligned to input index.
        """
        n = len(x)
        betas = np.full(n, np.nan)
        intercepts = np.full(n, np.nan)

        x_arr = x.values
        y_arr = y.values

        for i in range(self.window, n):
            x_win = x_arr[i - self.window:i]
            y_win = y_arr[i - self.window:i]

            x_mean = x_win.mean()
            y_mean = y_win.mean()

            #OLS slope and intercept
            cov = ((x_win - x_mean) * (y_win - y_mean)).mean()
            var = ((x_win - x_mean) ** 2).mean()

            if var == 0:
                continue

            beta = cov / var
            intercept = y_mean - beta * x_mean

            betas[i] = beta
            intercepts[i] = intercept

        return (
            pd.Series(betas, index=x.index, name="beta"),
            pd.Series(intercepts, index=x.index, name="intercept")
        )

    def compute_spread(self, x, y):
        """
        Compute rolling-OLS spread: y - beta*x - intercept.
        Returns (spread, beta_series, intercept_series), all index-aligned.
        NaN rows dropped.
        """
        beta, intercept = self._rolling_ols(x, y)
        
        spread = y - beta * x - intercept
        spread.name = "spread"

        mask = spread.notna()
        return spread[mask], beta[mask], intercept[mask]