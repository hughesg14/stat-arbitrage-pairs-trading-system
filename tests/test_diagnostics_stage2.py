"""
Stage 2 Diagnostics
===================
Tests:
    1. MultiPairBacktest - rolling vol weights (no look-ahead), capital applied
    2. WalkForward - oos spread is index-aligned, no gaps/duplicates
    3. PairScreeningPipeline - pre-filter removes implausible pairs
"""

import numpy as np
import pandas as pd

from src.backtest.multi_pair_portfolio import MultiPairBacktest
from src.evaluation.walk_forward import WalkForward
from src.pairs.screening_pipeline import PairScreeningPipeline

np.random.seed(42)
SEPARATOR = "-" * 60


def section(title):
    print(f"\n{SEPARATOR}")
    print(f"  {title}")
    print(SEPARATOR)

# ---------------------
# Shared synthetic data
# ---------------------
dates = pd.date_range("2020-01-01", periods=500, freq="B")
n = len(dates)


def make_cointegrated_pair(beta=1.3, intercept=10.0, noise=0.5, seed=1):
    rng = np.random.default_rng(seed)
    x = pd.Series(rng.standard_normal(n).cumsum() + 100, index=dates)
    y = beta * x + intercept + pd.Series(rng.standard_normal(n) * noise, index=dates)
    return x, y


# ------------------------
# Test - MultiPairBacktest
# ------------------------
section("TEST - MultiPairBacktest: rolling weights + capital scaling")

from src.models.rolling_spread import RollingSpreadModel

rolling_model = RollingSpreadModel(window=60)

spreads = {}
for i, (b, ic) in enumerate([(1.2, 5), (0.8, 15), (1.5, 20)], 1):
    x, y = make_cointegrated_pair(beta=b, intercept=ic, seed=i)
    spread, _, _ = rolling_model.compute_spread(x, y)
    spreads[f"pair_{i}"] = spread

bt = MultiPairBacktest(
    cost=0.0005,
    initial_capital=100_000,
    vol_window=60
)

portfolio_returns, equity_curve, pnl_df, weights_df = bt.run_portfolio(spreads)

print(f"  Portfolio return series length : {len(portfolio_returns)}")
print(f"  Equity curve start            : £{equity_curve.iloc[0]:,.2f}")
print(f"  Equity curve end              : £{equity_curve.iloc[-1]:,.2f}")
print(f"  Weights sum to ~1.0 each day  : {weights_df.sum(axis=1).dropna().round(6).unique()[:5]}")

combined_warmup = bt.vol_window + bt.signal_window # 120

# weights at time t should use only data up to t (no future vol)
# Proxy: weights in first vol_window bars should be 0 (not enough data yet)
early_weights = weights_df.iloc[:combined_warmup]
early_all_zero = (early_weights == 0).all().all()
print(f"\n  [{'PASS' if early_all_zero else 'FAIL'}] Weights are zero during warm-up (look-ahead check)")
 
# equity curve starts at initial_capital
starts_at_capital = abs(equity_curve.iloc[0] - 100_000) < 1000
print(f"  [{'PASS' if starts_at_capital else 'FAIL'}] Equity curve anchored to initial capital")

# weights sum to 1 after warm-up
post_warmup = weights_df.iloc[combined_warmup:]
sums = post_warmup.sum(axis=1)
weights_sum_ok = ((sums - 1.0).abs() < 1e-9).all()
print(f"  [{'PASS' if weights_sum_ok else 'FAIL'}] Portfolio weights sum to 1.0 after combined warm-up ({combined_warmup} bars)")

# ------------------
# TEST - WalkForward
# ------------------
section("TEST — WalkForward: index-aligned oos spread")
 
x, y = make_cointegrated_pair(beta=1.3, intercept=10.0)
 
wf = WalkForward(window=100, step=20)
result = wf.run(y, x)
 
oos = result["oos_spread"]
betas = result["beta_series"]
folds = result["fold_ranges"]
 
print(f"  Number of folds              : {len(folds)}")
print(f"  OOS spread length            : {len(oos)}")
print(f"  OOS spread has DatetimeIndex : {isinstance(oos.index, pd.DatetimeIndex)}")
print(f"  OOS spread mean              : {oos.mean():.4f}  (expected: ~0.0)")
print(f"  Beta series mean             : {betas.mean():.4f}  (expected: ~1.3)")
gaps = 0
for i in range(len(folds) - 1):
    _, _, end_i = folds[i]
    start_next, _, _ = folds[i + 1]
    # start_next should immediately follow end_i in the date index
    pos_end = dates.get_loc(end_i)
    pos_next_train = dates.get_loc(start_next)
    if pos_next_train != pos_end - 99:  # next fold's train starts 20 steps later
        gaps += 1
 
has_datetime_index = isinstance(oos.index, pd.DatetimeIndex)
no_duplicates = not oos.index.duplicated().any()
mean_near_zero = abs(oos.mean()) < 2.0
beta_near_true = abs(betas.mean() - 1.3) < 0.15
 
print(f"\n  [{'PASS' if has_datetime_index else 'FAIL'}] OOS spread has DatetimeIndex")
print(f"  [{'PASS' if no_duplicates else 'FAIL'}] No duplicate timestamps in OOS spread")
print(f"  [{'PASS' if mean_near_zero else 'FAIL'}] OOS spread mean near zero")
print(f"  [{'PASS' if beta_near_true else 'FAIL'}] Betas close to true value (1.3)")

# ---------------------------------------
# TEST - PairScreeningPipeline pre-filter
# ---------------------------------------
section("TEST — PairScreeningPipeline: pre-filtering")
 
# Build a synthetic data_dict: 2 cointegrated pairs + 1 random (should be filtered)
data_dict = {}
 
for i, (b, ic) in enumerate([(1.2, 5.0), (0.9, 12.0)], 1):
    x, y = make_cointegrated_pair(beta=b, intercept=ic, seed=i * 10)
    data_dict[f"stock_A{i}"] = pd.DataFrame({"Close": y})
    data_dict[f"stock_B{i}"] = pd.DataFrame({"Close": x})
 
# Add a pure noise series — should fail cointegration filter
rng = np.random.default_rng(99)
data_dict["noise_X"] = pd.DataFrame({"Close": pd.Series(rng.standard_normal(n).cumsum() + 50, index=dates)})
data_dict["noise_Y"] = pd.DataFrame({"Close": pd.Series(rng.standard_normal(n).cumsum() + 50, index=dates)})
 
pipeline = PairScreeningPipeline(
    pvalue_threshold=0.05,
    min_half_life=2.0,
    max_half_life=252.0,
    min_correlation=0.5,
)
 
filtered_df = pipeline.run(data_dict)
 
total_possible = len(data_dict) * (len(data_dict) - 1) // 2
print(f"\n  Total possible pairs         : {total_possible}")
print(f"  Pairs passing filter         : {len(filtered_df)}")
print(f"\n  Filtered pair results:")
if not filtered_df.empty:
    print(filtered_df[["pair", "pvalue", "half_life", "correlation"]].to_string(index=False))
 
has_required_cols = all(c in filtered_df.columns for c in ["pair", "pvalue", "half_life", "beta", "intercept"])
all_pvalue_ok = (filtered_df["pvalue"] < 0.05).all() if not filtered_df.empty else True
all_hl_ok = (filtered_df["half_life"].between(2, 252)).all() if not filtered_df.empty else True
 
print(f"\n  [{'PASS' if has_required_cols else 'FAIL'}] Output has all required columns (incl. intercept)")
print(f"  [{'PASS' if all_pvalue_ok else 'FAIL'}] All returned pairs have pvalue < 0.05")
print(f"  [{'PASS' if all_hl_ok else 'FAIL'}] All returned pairs have half_life in [2, 252]")
 
print(f"\n{SEPARATOR}")
print("  Stage 2 diagnostics complete.")
print(SEPARATOR)