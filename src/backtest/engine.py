import pandas as pd
import numpy as np

class MeanReversionBacktest:

    def __init__(self, entry_z=2.0, exit_z=0.5):
        self.entry_z = entry_z
        self.exit_z = exit_z

    def run(self, spread: pd.Series, zscore: pd.Series):

        positions = []
        position = 0
        pnl = []

        for i in range(1, len(spread)):

            z = zscore.iloc[i]
            ret = position * (
                spread.iloc[i] - spread.iloc[i-1]
            ) / spread.std()  # Return of the spread

            if position == 0:
                if z > self.entry_z:
                    position = -1  # Short spread
                elif z < -self.entry_z:
                    position = 1   # Long spread

            elif abs(z) < self.exit_z:
                position = 0  # Exit position

            positions.append(position)
            pnl.append(position * ret)

        return pd.Series(pnl, index=spread.index[1:]), pd.Series(positions, index=spread.index[1:])
    