from src.evaluation.metrics import PerformanceMetrics
import pandas as pd
import numpy as np
from src.backtest.costs import TransactionCostModel


np.random.seed(42)

pnl = pd.Series(np.random.normal(0, 1, 252))



metrics = PerformanceMetrics()

print(metrics.summary(pnl))


positions = pd.Series(np.random.choice([-1, 0, 1], 252))
cost_model = TransactionCostModel(cost_per_trade=0.01)
adjusted_pnl = cost_model.apply_costs(pnl, positions)

print(metrics.summary(adjusted_pnl))

