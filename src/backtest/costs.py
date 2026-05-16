import pandas as pd
import numpy as np

class TransactionCostModel:

    def __init__(self, cost_per_trade=0.0005):

        self.cost = cost_per_trade

    def apply_costs(self, pnl: pd.Series, positions: pd.Series) -> pd.Series:

        turnover = positions.diff().abs()

        costs = turnover * self.cost

        return pnl - costs