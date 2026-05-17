import numpy as np
import pandas as pd

class MultiPairBacktest:

    def __init__(self, cost=0.0005):
        self.cost = cost

    def compute_signals(self, spread, entry_z=1.0, exit_z=0.2):

        mean = spread.rolling(50).mean()
        std = spread.rolling(50).std()

        z = (spread - mean) / std

        position = np.zeros(len(spread))

        for i in range(1, len(spread)):

            if z.iloc[i] > entry_z:
                position[i] = -1  # Short spread

            elif z.iloc[i] < -entry_z:
                position[i] = 1   # Long spread

            elif abs(z.iloc[i]) < exit_z:
                position[i] = 0   # Exit position

            else:
                position[i] = position[i-1]  # Hold previous position

        
        return pd.Series(position, index=spread.index)

    def run_pair(self, spread):

        pos = self.compute_signals(spread)

        returns = spread

        pnl = pos.shift(1) * returns

        turnover = abs(pos.diff().fillna(0))

        pnl -= self.cost * turnover

        return pnl

    def run_portfolio(self, spreads_dict):

        all_pnls = []

        for name, spread in spreads_dict.items():

            pnl = self.run_pair(spread)
            all_pnls.append(pnl)

        portfolio_pnl = pd.concat(all_pnls, axis=1).mean(axis=1)

        return portfolio_pnl