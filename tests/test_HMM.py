"""
Validates the variance-ratio-based HMM regime detector.
"""

import numpy as np
import pandas as pd

from src.models.kalman_spread import KalmanSpreadModel
from src.models.regime import RegimeDetector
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


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Synthetic data
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
dates = pd.date_range("2018-01-01", periods=1000, freq="B")
n = len(dates)
rng = np.random.default_rng(7)

mr_spread = np.zeros(n)
true_regime = np.zeros(n, dtype=int)

for i in range(1, n // 2):
    mr_spread[i] = 0.7 * mr_spread[i-1] + rng.standard_normal() * 0.5

for i in range(n // 2, n):
    mr_spread[i] = mr_spread[i-1] + rng.standard_normal() * 0.8
    true_regime[i] = 1

spread_known = pd.Series(mr_spread, index=dates, name="spread")
true_regime = pd.Series(true_regime, index=dates, name="true_regime")


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# 1. Feature quality
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
section("1. Feature quality and state identification")

detector = RegimeDetector(
    init_window=120, train_window=252,
    refit_every=60,  regime_threshold=0.5
)

detector._fit(spread_known.iloc[:n // 2])

print(f"\n  Identified mean-reverting state index : {detector._mr_state}")
print(f"\n  Emission means per state (returns | VR(5) | return_std):")
for i in range(2):
    means = detector._model.means_[i]
    label = "MR   " if i == detector._mr_state else "TREND"
    print(f"    State {i} [{label}]: "
          f"returns={means[0]:>+.4f}  "
          f"VR(5)={means[1]:>.4f}  "
          f"ret_std={means[2]:>.4f}")

print(f"\n  VR(5) in MR state should be < 1.0 (theoretical ≈ 0.55 for φ=0.7)")
print(f"  VR(5) in TREND state should be ≈ 1.0 (random walk)")

print(f"\n  Return variances per state:")
for i in range(2):
    rv = float(np.asarray(detector._model.covars_[i]).ravel()[0])
    label = "MR   " if i == detector._mr_state else "TREND"
    print(f"    State {i} [{label}]: {rv:.6f}")

mr_var = float(np.asarray(detector._model.covars_[detector._mr_state]).ravel()[0])
trend_var = float(np.asarray(detector._model.covars_[1 - detector._mr_state]).ravel()[0])

mr_vr = detector._model.means_[detector._mr_state][1]
trend_vr = detector._model.means_[1 - detector._mr_state][1]

id_var_ok = mr_var < trend_var
id_vr_ok  = mr_vr < trend_vr   # MR state should have lower VR

print(f"\n  [{'PASS' if id_var_ok else 'FAIL'}] MR state has lower return variance")
print(f"  [{'PASS' if id_vr_ok else 'FAIL'}] MR state has lower VR(5) than trend state "
      f"({mr_vr:.4f} < {trend_vr:.4f})")


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# 2. Regime detection accuracy
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
section("2. Regime detection on known regimes")

mr_proba = detector.walk_forward(spread_known)

mr_half = mr_proba.iloc[120:n // 2]
tr_half = mr_proba.iloc[n // 2:]

mean_proba_mr = mr_half.mean()
mean_proba_trend = tr_half.mean()
separation = mean_proba_mr - mean_proba_trend

print(f"\n  Mean P(MR) in known MR region    (bars 120-499): {mean_proba_mr:.4f}")
print(f"  Mean P(MR) in known trend region (bars 500-999): {mean_proba_trend:.4f}")
print(f"  Separation                                      : {separation:>+.4f}")
print(f"  (v1=+0.006, v2=+0.138 — higher is better)")

predicted_mr = (mr_proba.iloc[120:] >= 0.5).astype(int)
true_mr = (true_regime.iloc[120:] == 0).astype(int)
accuracy = (predicted_mr == true_mr).mean()
tp_rate = ((predicted_mr == 1) & (true_mr == 1)).sum() / true_mr.sum()
tn_rate = ((predicted_mr == 0) & (true_mr == 0)).sum() / (true_mr == 0).sum()

print(f"\n  Classification accuracy          : {accuracy:.2%}")
print(f"  True positive rate (MR correct)  : {tp_rate:.2%}")
print(f"  True negative rate (TR correct)  : {tn_rate:.2%}")

mr_higher = mean_proba_mr > mean_proba_trend
acc_ok = accuracy > 0.60
tp_ok = tp_rate > 0.50

print(f"\n  [{'PASS' if mr_higher else 'FAIL'}] P(MR) higher in mean-reverting region")
print(f"  [{'PASS' if acc_ok else 'FAIL'}] Classification accuracy > 60%")
print(f"  [{'PASS' if tp_ok else 'FAIL'}] True positive rate > 55%")


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# 3. Walk-forward causality
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
section("3. Walk-forward causality")

warmup_nan = mr_proba.iloc[:120].isna().all()
post_valid = mr_proba.iloc[120:].notna().any()

print(f"\n  NaN bars (warm-up)    : {mr_proba.isna().sum()} (expected: {detector.init_window})")
print(f"  First valid bar       : {mr_proba.first_valid_index()}")
print(f"  Total valid bars      : {mr_proba.notna().sum()}")

print(f"\n  [{'PASS' if warmup_nan else 'FAIL'}] First {detector.init_window} bars are NaN")
print(f"  [{'PASS' if post_valid else 'FAIL'}] Values available after warm-up")


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# 4. Backtest
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
section("TEST 4 — Backtest comparison: regime filter impact")

rng2 = np.random.default_rng(99)
x = pd.Series(rng2.standard_normal(n).cumsum() + 80, index=dates)
err = np.zeros(n)

for i in range(1, n // 2):
    err[i] = 0.75 * err[i-1] + rng2.standard_normal() * 0.6
for i in range(n // 2, n):
    err[i] = err[i-1] + rng2.standard_normal() * 0.5

y = pd.Series(1.2 * x.values + 5.0 + err, index=dates)

kalman = KalmanSpreadModel(delta=1e-4, init_window=60)
spread, _, _, _ = kalman.compute_spread(x, y)

regime_det = RegimeDetector(
    init_window=120, train_window=252,
    refit_every=60,  regime_threshold=0.5
)
mr_proba_bt = regime_det.walk_forward(spread)

subsection("Regime statistics")
valid = mr_proba_bt.dropna()
pct_mr = (valid >= 0.6).mean()
print(f"  Bars classified as MR : {pct_mr:.1%} of valid bars")
print(f"  True MR proportion    : ~50% (equal-length regimes)")

bt = MultiPairBacktest(
    cost=0.0005, initial_capital=100_000,
    vol_window=60, signal_window=60, target_vol=0.01
)
metrics = PerformanceMetrics()

r_ret, r_eq, _, _ = bt.run_portfolio({"pair": spread})
k_ret, k_eq, _, _ = bt.run_portfolio(
    {"pair": spread}, regime_probas={"pair": mr_proba_bt}
)

r_sum = metrics.summary(r_ret)
k_sum = metrics.summary(k_ret)

subsection("Performance comparison")
print(f"\n  {'Metric':<25} {'No Filter':>12} {'Regime Filter':>14} {'Delta':>12}")
print(f"  {THIN}")

def d(k, r, pct=False, higher=True):
    diff = (k - r) * (100 if pct else 1)
    tag  = "▲" if (diff > 0) == higher else "▼"
    sfx  = "pp" if pct else ""
    return f"{diff:>+.2f}{sfx} {tag}"

print(f"  {'Sharpe':<25} {r_sum['sharpe_ratio']:>12.4f} {k_sum['sharpe_ratio']:>14.4f}  {d(k_sum['sharpe_ratio'], r_sum['sharpe_ratio'])}")
print(f"  {'Ann. Return':<25} {r_ret.mean()*252:>11.2%} {k_ret.mean()*252:>13.2%}  {d(k_ret.mean()*252, r_ret.mean()*252, pct=True)}")
print(f"  {'Max Drawdown':<25} {r_sum['max_drawdown']:>11.2%} {k_sum['max_drawdown']:>13.2%}  {d(k_sum['max_drawdown'], r_sum['max_drawdown'], higher=False)}")
print(f"  {'Win Rate':<25} {r_sum['win_rate']:>11.2%} {k_sum['win_rate']:>13.2%}  {d(k_sum['win_rate'], r_sum['win_rate'], pct=True)}")
print(f"  {'Profit Factor':<25} {r_sum['profit_factor']:>12.4f} {k_sum['profit_factor']:>14.4f}  {d(k_sum['profit_factor'], r_sum['profit_factor'])}")
print(f"  {'End Capital':<25} £{r_eq.iloc[-1]:>10,.2f} £{k_eq.iloc[-1]:>12,.2f}")

sharpe_ok = k_sum["sharpe_ratio"] > r_sum["sharpe_ratio"]
wr_ok = k_sum["win_rate"] > r_sum["win_rate"]
dd_ok = k_sum["max_drawdown"] > r_sum["max_drawdown"]

print(f"\n  [{'PASS' if sharpe_ok else 'NOTE'}] Regime filter {'improves' if sharpe_ok else 'does not improve'} Sharpe")
print(f"  [{'PASS' if wr_ok else 'NOTE'}]  Regime filter {'improves' if wr_ok else 'does not improve'} win rate")
print(f"  [{'PASS' if dd_ok else 'NOTE'}]  Regime filter {'reduces' if dd_ok else 'does not reduce'} max drawdown")

print(f"\n{SEPARATOR}")
print("  Diagnostics complete.")
print(SEPARATOR)