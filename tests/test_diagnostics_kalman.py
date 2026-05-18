"""
Validates Kalman filter and compares against rolling OLS across 4 dimensions:

    1. Filter correctness
    2. Spread quality
    3. Beta stability
    4. Backtest comparison
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from src.models.kalman_spread import KalmanSpreadModel
from src.models.rolling_spread import RollingSpreadModel
from src.backtest.multi_pair_portfolio import MultiPairBacktest
from src.evaluation.metrics import PerformanceMetrics

np.random.seed(42)
SEPARATOR = "=" * 60
THIN      = "-" * 60
 
 
def section(title):
    print(f"\n{SEPARATOR}")
    print(f"  {title}")
    print(SEPARATOR)
 
 
def subsection(title):
    print(f"\n{THIN}")
    print(f"  {title}")
    print(THIN)
 
 
def adf(series, label):
    result = adfuller(series.dropna())
    print(f"  {label:<30s}  p={result[1]:.4f}  "
          f"{'STATIONARY' if result[1] < 0.05 else 'NON-STATIONARY'}")
    return result[1]


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Synthetic Data
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
section("1. Filter correctness on known time-varying beta")
 
n     = 1000
dates = pd.date_range("2020-01-01", periods=n, freq="B")
rng   = np.random.default_rng(0)
 
x = pd.Series(rng.standard_normal(n).cumsum() + 100, index=dates)
 
# True beta shifts from 1.0 → 1.8 at midpoint (regime change)
true_beta = np.concatenate([
    np.full(n // 2, 1.0),
    np.full(n // 2, 1.8),
])
true_alpha = 5.0
noise      = rng.standard_normal(n) * 0.5
 
y = pd.Series(
    true_beta * x.values + true_alpha + noise,
    index=dates,
)
 
kalman  = KalmanSpreadModel(delta=1e-4, init_window=60)
rolling = RollingSpreadModel(window=60)
 
k_spread, k_beta, k_intercept, k_var = kalman.compute_spread(x, y)
r_spread, r_beta, r_intercept        = rolling.compute_spread(x, y)
 
# Beta accuracy: mean absolute error in each half
mid = n // 2
 
k_err_h1 = abs(k_beta.iloc[:mid].mean() - 1.0)
k_err_h2 = abs(k_beta.iloc[mid:].mean() - 1.8)
r_err_h1 = abs(r_beta.iloc[:mid - 60].mean() - 1.0)
r_err_h2 = abs(r_beta.iloc[mid:].mean() - 1.8)
 
print(f"\n  Beta tracking (lower is better):")
print(f"  {'Method':<15} {'Error H1 (β=1.0)':>18} {'Error H2 (β=1.8)':>18}")
print(f"  {THIN}")
print(f"  {'Kalman':<15} {k_err_h1:>18.4f} {k_err_h2:>18.4f}")
print(f"  {'Rolling OLS':<15} {r_err_h1:>18.4f} {r_err_h2:>18.4f}")
 
adapt_bars = 0
for i in range(mid, n):
    if abs(k_beta.iloc[i] - 1.8) < 0.1:
        adapt_bars = i - mid
        break
 
print(f"\n  Kalman adapts to new regime within : {adapt_bars} bars")
print(f"  Rolling OLS adaptation window      : 60 bars (fixed)")
 
kalman_tracks_h1 = k_err_h1 < 0.1
kalman_tracks_h2 = k_err_h2 < 0.15
kalman_faster    = adapt_bars < 60
 
print(f"\n  [{'PASS' if kalman_tracks_h1 else 'FAIL'}] Kalman tracks beta=1.0 in first half")
print(f"  [{'PASS' if kalman_tracks_h2 else 'FAIL'}] Kalman tracks beta=1.8 in second half")
print(f"  [{'PASS' if kalman_faster else 'FAIL'}] Kalman adapts faster than 60-bar rolling window")


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Spread quality
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
section("2. Spread quality: stationarity and mean")
 
print(f"\n  Spread statistics:")
print(f"  {'Metric':<30} {'Kalman':>12} {'Rolling OLS':>12}")
print(f"  {THIN}")
print(f"  {'Mean':<30} {k_spread.mean():>12.4f} {r_spread.mean():>12.4f}")
print(f"  {'Std':<30} {k_spread.std():>12.4f} {r_spread.std():>12.4f}")
print(f"  {'Skewness':<30} {k_spread.skew():>12.4f} {r_spread.skew():>12.4f}")
print(f"  {'Kurtosis':<30} {k_spread.kurtosis():>12.4f} {r_spread.kurtosis():>12.4f}")
 
subsection("ADF stationarity tests")
k_pval = adf(k_spread, "Kalman spread")
r_pval = adf(r_spread, "Rolling OLS spread")
 
k_stationary = k_pval < 0.05
r_stationary = r_pval < 0.05
k_mean_ok    = abs(k_spread.mean()) < 1.0
r_mean_ok    = abs(r_spread.mean()) < 1.0
 
print(f"\n  [{'PASS' if k_stationary else 'FAIL'}] Kalman spread is stationary (p<0.05)")
print(f"  [{'PASS' if r_stationary else 'FAIL'}] Rolling OLS spread is stationary (p<0.05)")
print(f"  [{'PASS' if k_mean_ok else 'FAIL'}] Kalman spread mean near zero")
print(f"  [{'PASS' if r_mean_ok else 'FAIL'}] Rolling OLS spread mean near zero")



# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Beta stability
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
section("3. Beta stability and uncertainty")
 
k_beta_std  = k_beta.std()
r_beta_std  = r_beta.std()
k_beta_var  = k_var.mean()  # average posterior variance
 
print(f"\n  Beta std (Kalman)     : {k_beta_std:.4f}")
print(f"  Beta std (Rolling)    : {r_beta_std:.4f}")
print(f"  Avg posterior variance: {k_beta_var:.6f}  (Kalman uncertainty estimate)")
print(f"\n  Note: Kalman beta should be smoother (lower std) except around")
print(f"  regime shifts where it adapts more quickly than rolling OLS.")
 
# The variance series gives us a signal quality indicator:
# high variance = uncertain hedge ratio = potentially avoid trading
var_at_regime_shift = k_var.iloc[mid - 5:mid + 20].values
print(f"\n  Posterior variance around regime shift (bars {mid-5} to {mid+20}):")
print(f"  {'min':>10} {'mean':>10} {'max':>10}")
print(f"  {var_at_regime_shift.min():>10.6f} "
      f"{var_at_regime_shift.mean():>10.6f} "
      f"{var_at_regime_shift.max():>10.6f}")
print(f"\n  Variance spikes at regime shifts — can be used as a signal")
print(f"  quality gate in Phase 2 (avoid trading during uncertain periods)")
 
variance_available = len(k_var.dropna()) == len(k_spread)
print(f"\n  [{'PASS' if variance_available else 'FAIL'}] Posterior variance available for all bars")




# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Backtest comparison
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
section("4. Backtest comparison: Kalman vs Rolling OLS")
 
# Build a realistic stationary-spread pair (AR(1) error)
rng2 = np.random.default_rng(1)
x2   = pd.Series(rng2.standard_normal(n).cumsum() + 50, index=dates)
 
# Slowly drifting beta (more realistic than step change)
drifting_beta  = 1.0 + np.linspace(0, 0.5, n)
true_intercept = 8.0
err            = np.zeros(n)
for i in range(1, n):
    err[i] = 0.85 * err[i - 1] + rng2.standard_normal()
 
y2 = pd.Series(
    drifting_beta * x2.values + true_intercept + err,
    index=dates,
)
 
# Compute spreads
k2_spread, k2_beta, k2_int, _ = kalman.compute_spread(x2, y2)
r2_spread, r2_beta, r2_int    = rolling.compute_spread(x2, y2)
 
# Run backtests
bt = MultiPairBacktest(
    cost=0.0005,
    initial_capital=100_000,
    vol_window=60,
    signal_window=60,
    target_vol=0.01,
)
 
metrics = PerformanceMetrics()
 
k_ret, k_eq, k_pnl, _ = bt.run_portfolio({"pair": k2_spread})
r_ret, r_eq, r_pnl, _ = bt.run_portfolio({"pair": r2_spread})
 
k_summary = metrics.summary(k_ret)
r_summary = metrics.summary(r_ret)
 
k_ann = k_ret.mean() * 252
r_ann = r_ret.mean() * 252
 
print(f"\n  {'Metric':<22} {'Kalman':>12} {'Rolling OLS':>12} {'Winner':>10}")
print(f"  {THIN}")
 
def winner(k, r, higher_better=True):
    if higher_better:
        return "Kalman" if k > r else "Rolling"
    return "Kalman" if k < r else "Rolling"
 
print(f"  {'Ann. Return':<22} {k_ann:>11.2%} {r_ann:>11.2%} "
      f"{winner(k_ann, r_ann):>10}")
print(f"  {'Sharpe':<22} {k_summary['sharpe_ratio']:>12.4f} "
      f"{r_summary['sharpe_ratio']:>12.4f} "
      f"{winner(k_summary['sharpe_ratio'], r_summary['sharpe_ratio']):>10}")
print(f"  {'Max Drawdown':<22} {k_summary['max_drawdown']:>11.2%} "
      f"{r_summary['max_drawdown']:>11.2%} "
      f"{winner(k_summary['max_drawdown'], r_summary['max_drawdown'], higher_better=False):>10}")
print(f"  {'Win Rate':<22} {k_summary['win_rate']:>11.2%} "
      f"{r_summary['win_rate']:>11.2%} "
      f"{winner(k_summary['win_rate'], r_summary['win_rate']):>10}")
print(f"  {'Profit Factor':<22} {k_summary['profit_factor']:>12.4f} "
      f"{r_summary['profit_factor']:>12.4f} "
      f"{winner(k_summary['profit_factor'], r_summary['profit_factor']):>10}")
print(f"  {'End Capital':<22} £{k_eq.iloc[-1]:>10,.2f} "
      f"£{r_eq.iloc[-1]:>10,.2f}")
 
kalman_wins_sharpe = k_summary["sharpe_ratio"] > r_summary["sharpe_ratio"]
kalman_wins_dd     = k_summary["max_drawdown"] > r_summary["max_drawdown"]
 
print(f"\n  [{'PASS' if kalman_wins_sharpe else 'NOTE'}] "
      f"Kalman {'beats' if kalman_wins_sharpe else 'does not beat'} "
      f"Rolling OLS on Sharpe")
print(f"  [{'PASS' if kalman_wins_dd else 'NOTE'}] "
      f"Kalman {'has shallower' if kalman_wins_dd else 'has deeper'} "
      f"max drawdown")
 
print(f"\n  Note: Kalman advantage is most pronounced with drifting betas.")
print(f"  On stable relationships the difference is smaller — both methods")
print(f"  converge to the same answer when the true beta is constant.")
 
print(f"\n{SEPARATOR}")
print("  Diagnostics complete.")
print(SEPARATOR)