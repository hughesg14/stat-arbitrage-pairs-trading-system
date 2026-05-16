import numpy as np
import pandas as pd


class WalkForward:

    def __init__(self, window=100, step=20):
        self.window = window
        self.step = step

    def run(self, y: pd.Series, x: pd.Series):
        
        betas = []
        out_sample_spreads = []

        for start in range(0, len(y) - self.window - self.step, self.step):

            y_train = y.iloc[start:start + self.window]
            x_train = x.iloc[start:start + self.window]

            beta = np.polyfit(x_train, y_train, 1)[0]
            betas.append(beta)

            y_test = y.iloc[start + self.window:start + self.window + self.step]
            x_test = x.iloc[start + self.window:start + self.window + self.step]

            spread = y_test - beta * x_test
            out_sample_spreads.append(spread)
        
        return {
            "betas": betas,
            "spreads": out_sample_spreads
        }

