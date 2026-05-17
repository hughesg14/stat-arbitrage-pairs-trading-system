import numpy as np
import pandas as pd

class MultiPairBacktest:

    def __init__(self, cost=0.0005):
        self.cost = cost

    def compute_signals(self, spread, entry_z=2.0, exit_z=0.5, window=60):

        rolling_mean = spread.rolling(window).mean()
        rolling_std = spread.rolling(window).std()

        z_score = (spread - rolling_mean) / rolling_std
        z_score = z_score.fillna(0)

        position = np.zeros(len(spread))

        for t in range(1, len(spread)):

            if z_score.iloc[t] > entry_z:
                position[t] = -1

            elif z_score.iloc[t] < -entry_z:
                position[t] = 1

            elif abs(z_score.iloc[t]) < exit_z:
                position[t] = 0

            else:
                position[t] = position[t - 1]

        return pd.Series(position, index=spread.index)

    def run_pair(self, spread):

        pos = self.compute_signals(spread)

        returns = spread.diff().fillna(0)

        pnl = pos.shift(1) * returns

        turnover = abs(pos.diff().fillna(0))

        pnl -= self.cost * turnover

        return pnl

    def run_portfolio(self, spreads):

        pnls = {}
        vol = {}

        for name, spread in spreads.items():

            pnl = self.run_pair(spread)

            pnls[name] = pnl

            vol[name] = pnl.std()

        # compute inverse volatility weights
        inv_vol = {k: 1 / v for k, v in vol.items() if v > 0}

        total = sum(inv_vol.values())
        weights = {k: v / total for k, v in inv_vol.items()}

        # align and combine
        portfolio_pnl = sum(
            weights[name] * pnls[name]
            for name in pnls
        )

        return portfolio_pnl