import numpy as np
import pandas as pd
from src.backtest.costs import TransactionCostModel

np.random.seed(42)

positions = pd.Series(np.random.choice([-1, 0, 1], 200))
pnl = pd.Series(np.random.normal(0, 1, 200))

cost_model = TransactionCostModel(cost_per_trade=0.01)
adjusted_pnl = cost_model.apply_costs(pnl, positions)

print("Original PnL:", pnl.head())
print("Adjusted PnL:", adjusted_pnl.head())
print("Total Original PnL:", pnl.sum())
print("Total Adjusted PnL:", adjusted_pnl.sum())
print((adjusted_pnl.sum() < pnl.sum()))  # Should be True