"""
Stage 1 Diagnostics
===================
Test the following fixes:
    1. SpreadModel intercept
    2. RollingSpreadModel intercept
    3. MeanReversionBacktest look-ahead bias removal
"""

import numpy as np
import pandas as pd
import sys

from src.models.spread import SpreadModel
from src.models.rolling_spread import RollingSpreadModel
from src.backtest.engine import MeanReversionBacktest


np.random.seed(42)
SEPARATOR = "-" * 60



def section(title):
    print(f"\n{SEPARATOR}")
    print(f" {title}")
    print(SEPARATOR)

# ========================
# 1. SpreadModel intercept
# ========================
section("TEST - SpreadModel: spread should be zero-mean")

n = 500
x = pd.Series(np.random.randn(n).cumsum() + 100)
true_beta = 1.5
true_intercept = 20.0
y = true_beta * x + true_intercept + pd.Series(np.random.randn(n) * 0.5)

model = SpreadModel()
beta, intercept = model.fit_hedge_ratio(y, x)
spread = model.calculate_spread(y, x)

print(f"  True beta:       {true_beta:.4f}   | Fitted beta:       {beta:.4f}")
print(f"  True intercept:  {true_intercept:.4f}   | Fitted intercept:  {intercept:.4f}")
print(f"  Spread mean:     {spread.mean():.6f}   (expected: ~0.0)")
print(f"  Spread std:      {spread.std():.6f}")

mean_ok = abs(spread.mean()) < 0.5
beta_ok = abs(beta - true_beta) < 0.05
print(f"\n  [{'PASS' if mean_ok else 'FAIL'}] Spread mean near zero")
print(f"  [{'PASS' if beta_ok else 'FAIL'}] Beta recovered correctly")

# ============================
# 2. RollingSpreadModel intercept
# ============================
section("TEST - RollingSpreadModel: rolling spread shoul dbe near zero-mean")

window = 60
rolling_model = RollingSpreadModel(window=window)
spread_r, beta_r, intercept_r = rolling_model.compute_spread(x, y)

print(f"  Points returned:     {len(spread_r)}  (expected: {n - window})")
print(f"  Spread mean:         {spread_r.mean():.6f}   (expected: ~0.0)")
print(f"  Spread std:          {spread_r.std():.6f}")
print(f"  Beta series mean:    {beta_r.mean():.4f}   (expected: ~{true_beta})")
print(f"  Intercept mean:      {intercept_r.mean():.4f}  (expected: ~{true_intercept})")
 
r_mean_ok = abs(spread_r.mean()) < 1.0
r_beta_ok = abs(beta_r.mean() - true_beta) < 0.1
print(f"\n  [{'PASS' if r_mean_ok else 'FAIL'}] Rolling spread mean near zero")
print(f"  [{'PASS' if r_beta_ok else 'FAIL'}] Rolling beta near true value")

# =============================================
# 3. MeanReversionBacktest - no look-ahead bias
# =============================================
section("TEST - MeanReversionBacktest: no look-ahead bias in std scaling")

t = np.arange(500)
spread_stat = pd.Series(
    np.sin(t / 20) * 2 + np.random.randn(500) * 0.3,
    name = "spread"
)

roll_mean = spread_stat.rolling(60).mean()
roll_std = spread_stat.rolling(60).std()
zscore = ((spread_stat - roll_mean) / roll_std).fillna(0)

bt = MeanReversionBacktest(entry_z=1.5, exit_z=0.3, std_window=60)
pnl, positions = bt.run(spread_stat, zscore)

print(f"  PnL length:          {len(pnl)}  (expected: {len(spread_stat) - 1})")
print(f"  Non-zero positions:  {(positions != 0).sum()}")
print(f"  PnL mean:            {pnl.mean():.6f}")
print(f"  PnL std:             {pnl.std():.6f}")
print(f"  Sharpe (annualised): {(pnl.mean() / pnl.std()) * np.sqrt(252):.4f}")
 
full_series_std = spread_stat.std()
rolling_std_at_mid = spread_stat.iloc[:250].std()  # half-series std
print(f"\n  Full-series std:     {full_series_std:.4f}")
print(f"  Half-series std:     {rolling_std_at_mid:.4f}")
 
length_ok = len(pnl) == len(spread_stat) - 1
trades_ok = (positions != 0).sum() > 0
print(f"\n  [{'PASS' if length_ok else 'FAIL'}] PnL series correct length")
print(f"  [{'PASS' if trades_ok else 'FAIL'}] Backtest generated trades")
 
print(f"\n{SEPARATOR}")
print("  Stage 1 diagnostics complete.")
print(SEPARATOR)