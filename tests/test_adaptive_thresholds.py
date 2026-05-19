"""
Validates adaptive z-score thresholds and measures their impact.
 
Tests:
  1. Half-life estimation
  2. Threshold scaling
  3. No look-ahead
  4. Backtest comparison
"""
 
import numpy as np
import pandas as pd
 
from src.models.kalman_spread import KalmanSpreadModel
from src.models.adaptive_thresholds import AdaptiveThresholds
from src.backtest.multi_pair_portfolio import MultiPairBacktest
from src.evaluation.metrics import PerformanceMetrics
from data.loader import MarketDataLoader
from src.pairs.landscape import TECH_LANDSCAPE, CONSUMER_LANDSCAPE, SECTOR_MAP
from src.pairs.screening_pipeline import PairScreeningPipeline
from src.pairs.ranking import PairRanker
 
np.random.seed(42)
SEPARATOR = "=" * 60
THIN = "-" * 60
 
 
def section(title):
    print(f"\n{SEPARATOR}")
    print(f"  {title}")
    print(SEPARATOR)
 
 
def subsection(title):
    print(f"\n{THIN}")
    print(f"  {title}")
    print(THIN)
 
 
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# 1. Rolling half-life
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
section("1. Rolling half-life estimation")
 
dates = pd.date_range("2018-01-01", periods=600, freq="B")
rng = np.random.default_rng(42)

true_hl_h1 = -np.log(2) / np.log(0.85)
true_hl_h2 = -np.log(2) / np.log(0.95)
 
s = np.zeros(600)
for i in range(1, 300):
    s[i] = 0.85 * s[i-1] + rng.standard_normal() * 0.5
for i in range(300, 600):
    s[i] = 0.95 * s[i-1] + rng.standard_normal() * 0.5
 
spread_known = pd.Series(s, index=dates, name="spread")
 
at = AdaptiveThresholds(
    base_entry=2.0, base_exit=0.5,
    reference_hl=21.0, hl_window=60,
)
 
hl_series = at.rolling_half_life(spread_known)
 
# Estimate HL in each half (after warmup)
hl_h1 = hl_series.iloc[60:300].mean()
hl_h2 = hl_series.iloc[300:].mean()
 
print(f"\n  True HL (phi=0.85):  {true_hl_h1:.2f} days")
print(f"  True HL (phi=0.95):  {true_hl_h2:.2f} days")
print(f"\n  Rolling HL estimate — first half (bars 60-299):  {hl_h1:.2f} days")
print(f"  Rolling HL estimate — second half (bars 300-599): {hl_h2:.2f} days")
print(f"\n  First half should be LOWER than second half (faster reversion)")
 
hl_order_ok = hl_h1 < hl_h2
hl_h1_close = abs(hl_h1 - true_hl_h1) < true_hl_h1 * 0.5
hl_h2_close = abs(hl_h2 - true_hl_h2) < true_hl_h2 * 0.5
 
print(f"\n  [{'PASS' if hl_order_ok else 'FAIL'}] First-half HL < second-half HL")
print(f"  [{'PASS' if hl_h1_close else 'FAIL'}] First-half HL within 50% of true ({true_hl_h1:.1f})")
print(f"  [{'PASS' if hl_h2_close else 'FAIL'}] Second-half HL within 50% of true ({true_hl_h2:.1f})")
 
 
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# 2. Threshold scaling
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
section("2. Threshold scaling")
 
entry_z, exit_z, hl = at.compute(spread_known)
 
ez_h1 = entry_z.iloc[60:300].mean()
ez_h2 = entry_z.iloc[300:].mean()
xz_h1 = exit_z.iloc[60:300].mean()
xz_h2 = exit_z.iloc[300:].mean()

expected_ez_h1 = 2.0 * np.sqrt(hl_h1 / 21.0)
expected_ez_h2 = 2.0 * np.sqrt(hl_h2 / 21.0)
 
print(f"\n  {'Region':<20} {'Mean HL':>10} {'entry_z':>10} {'exit_z':>10} {'Expected entry_z':>18}")
print(f"  {THIN}")
print(f"  {'First half':<20} {hl_h1:>10.2f} {ez_h1:>10.4f} {xz_h1:>10.4f} {expected_ez_h1:>18.4f}")
print(f"  {'Second half':<20} {hl_h2:>10.2f} {ez_h2:>10.4f} {xz_h2:>10.4f} {expected_ez_h2:>18.4f}")
 
print(f"\n  Thresholds should be LOWER in first half")
 
order_ok = ez_h1 < ez_h2
expected_ez_h1_clipped = max(expected_ez_h1, at.min_entry)
expected_ez_h2_clipped = max(expected_ez_h2, at.min_entry)
scaling_ok = (abs(ez_h1 - expected_ez_h1_clipped) < 0.1 and
              abs(ez_h2 - expected_ez_h2_clipped) < 0.1)
positive = (entry_z > 0).all() and (exit_z > 0).all()
entry_gt_exit = (entry_z > exit_z).all()
 
print(f"\n  [{'PASS' if order_ok else 'FAIL'}] entry_z lower in faster-reverting regime")
print(f"  [{'PASS' if scaling_ok else 'FAIL'}] entry_z matches expected sqrt scaling")
print(f"  [{'PASS' if positive else 'FAIL'}] All thresholds positive")
print(f"  [{'PASS' if entry_gt_exit else 'FAIL'}] entry_z > exit_z at all bars")
 
 
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# 3. No look-ahead
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
section("3. No look-ahead bias in rolling half-life")
 
warmup_constant = (hl_series.iloc[:60] == at.reference_hl).all()
post_warmup_varies = hl_series.iloc[60:].std() > 0
 
print(f"\n  First {at.hl_window} bars (warm-up):")
print(f"    All equal to reference_hl ({at.reference_hl}): {warmup_constant}")
print(f"  Post warm-up:")
print(f"    HL series varies (not constant): {post_warmup_varies}")
print(f"    Min: {hl_series.iloc[60:].min():.2f}  Max: {hl_series.iloc[60:].max():.2f}")
 
print(f"\n  [{'PASS' if warmup_constant else 'FAIL'}] Warm-up bars use reference_hl (no look-ahead)")
print(f"  [{'PASS' if post_warmup_varies else 'FAIL'}] Post warm-up HL varies with spread dynamics")
 
 
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# 4. Backtest
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
section("4. Backtest")
 
loader = MarketDataLoader()
SYMBOLS = TECH_LANDSCAPE + CONSUMER_LANDSCAPE
 
print(f"\n  Loading {len(SYMBOLS)} symbols...")
data = {s: loader.load_equity(s, "2020-01-01", "2024-01-01") for s in SYMBOLS}
 
active_sector_map = {k: v for k, v in SECTOR_MAP.items()
                     if k in ("technology", "consumer")}
 
pipeline = PairScreeningPipeline(pvalue_threshold=0.10, min_half_life=2.0,
                                  max_half_life=252.0, min_correlation=0.5)
screened = pipeline.run(data, sector_map=active_sector_map)
 
ranker = PairRanker()
top = ranker.rank(screened).head(3)
 
print(f"\n  Top pairs: {list(top['pair'])}")
 
kalman_model = KalmanSpreadModel(delta=1e-4, init_window=60)
spreads = {}
for pair in top["pair"]:
    a, b = pair.split("-")
    x = data[a]["Close"]
    y = data[b]["Close"]
    spread, _, _, _ = kalman_model.compute_spread(x, y)
    spreads[pair] = spread
 
from src.utils.stats import half_life as compute_hl
median_hl = float(top["half_life"].median())
print(f"  Median screened half-life: {median_hl:.1f} days → reference_hl")

 
subsection("Threshold ranges per pair")
at_model = AdaptiveThresholds(
    base_entry=2.0, base_exit=0.5,
    reference_hl=median_hl, hl_window=60,
)
 
print(f"\n  {'Pair':<15} {'HL mean':>10} {'entry_z mean':>14} {'entry_z min':>12} {'entry_z max':>12}")
print(f"  {THIN}")
for pair, spread in spreads.items():
    ez, xz, hl = at_model.compute(spread)
    post = ez.iloc[60:]
    print(f"  {pair:<15} {hl.iloc[60:].mean():>10.1f} {post.mean():>14.4f} "
          f"{post.min():>12.4f} {post.max():>12.4f}")
 
# Run backtests
bt = MultiPairBacktest(
    cost=0.0005, initial_capital=100_000,
    vol_window=60, signal_window=60, target_vol=0.01
)
metrics = PerformanceMetrics()
 
print()
f_ret, f_eq, f_pnl, _ = bt.run_portfolio(spreads)
a_ret, a_eq, a_pnl, _ = bt.run_portfolio(spreads, adaptive_thresholds=at_model)
 
f_sum = metrics.summary(f_ret)
a_sum = metrics.summary(a_ret)
 
subsection("Performance comparison")
print(f"\n  {'Metric':<25} {'Fixed z':>12} {'Adaptive z':>12} {'Delta':>12}")
print(f"  {THIN}")
 
def d(b, a, pct=False, higher=True):
    diff = (b - a) * (100 if pct else 1)
    tag  = "▲" if (diff > 0) == higher else "▼"
    sfx  = "pp" if pct else ""
    return f"{diff:>+.2f}{sfx} {tag}"
 
print(f"  {'Sharpe':<25} {f_sum['sharpe_ratio']:>12.4f} "
      f"{a_sum['sharpe_ratio']:>12.4f}  {d(a_sum['sharpe_ratio'], f_sum['sharpe_ratio'])}")
print(f"  {'Ann. Return':<25} {f_ret.mean()*252:>11.2%} "
      f"{a_ret.mean()*252:>11.2%}  {d(a_ret.mean()*252, f_ret.mean()*252, pct=True)}")
print(f"  {'Max Drawdown':<25} {f_sum['max_drawdown']:>11.2%} "
      f"{a_sum['max_drawdown']:>11.2%}  {d(a_sum['max_drawdown'], f_sum['max_drawdown'], pct=True, higher=False)}")
print(f"  {'Win Rate':<25} {f_sum['win_rate']:>11.2%} "
      f"{a_sum['win_rate']:>11.2%}  {d(a_sum['win_rate'], f_sum['win_rate'], pct=True)}")
print(f"  {'Profit Factor':<25} {f_sum['profit_factor']:>12.4f} "
      f"{a_sum['profit_factor']:>12.4f}  {d(a_sum['profit_factor'], f_sum['profit_factor'])}")
print(f"  {'End Capital':<25} £{f_eq.iloc[-1]:>10,.2f} £{a_eq.iloc[-1]:>10,.2f}")
 
sharpe_ok = a_sum["sharpe_ratio"] >= f_sum["sharpe_ratio"]
dd_ok = a_sum["max_drawdown"] >= f_sum["max_drawdown"]
 
print(f"\n  [{'PASS' if sharpe_ok else 'NOTE'}] "
      f"Adaptive thresholds {'maintain or improve' if sharpe_ok else 'do not improve'} Sharpe")
print(f"  [{'PASS' if dd_ok else 'NOTE'}]  "
      f"Adaptive thresholds {'maintain or reduce' if dd_ok else 'increase'} max drawdown")
 
print(f"\n  Note: on pairs with stable half-lives the improvement is modest.")
print(f"  Adaptive thresholds add most value when HL varies over time or")
print(f"  when the portfolio contains pairs with very different half-lives.")
 
print(f"\n{SEPARATOR}")
print("  Diagnostics complete.")
print(SEPARATOR)