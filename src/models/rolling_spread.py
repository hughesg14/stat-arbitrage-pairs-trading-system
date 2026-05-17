import numpy as np
import pandas as pd

class RollingSpreadModel:

    def __init__(self, window=60):
        self.window = window

    def rolling_beta(self, x, y):

        betas = []

        for i in range(len(x)):

            if i < self.window:
                betas.append(np.nan)
                continue

            x_win = x.iloc[i-self.window:i]
            y_win = y.iloc[i-self.window:i]

            beta = np.cov(y_win, x_win)[0, 1] / np.var(x_win)
            betas.append(beta)

        return pd.Series(betas, index=x.index)

    def compute_spread(self, x, y):

        beta = self.rolling_beta(x, y)

        spread = y - beta * x

        return spread.dropna(), beta.dropna()