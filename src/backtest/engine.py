import pandas as pd
import numpy as np

class MeanReversionBacktest:

    def __init__(self, entry_z=2.0, exit_z=0.5):
        self.entry_z = entry_z
        self.exit_z = exit_z

    def run(self, spread: pd.Series, zscore: pd.Series):

        position = 0
        pnl = []

        for i in range(1, len(spread)):

            z = zscore.iloc[i]
            ret = spread.iloc[i] - spread.iloc[i-1]

            if position == 0:
                if z > self.entry_z:
                    position = -1  # Short spread
                elif z < -self.entry_z:
                    position = 1   # Long spread

            elif abs(z) < self.exit_z:
                position = 0  # Exit position

            pnl.append(position * ret)

        return pd.Series(pnl, index=spread.index[1:])
    