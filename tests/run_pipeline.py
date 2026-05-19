"""
End-to-end integration runner for the stat-arb pipeline.

Comparisons:
    Baseline - Rolling OLS spread, no filter
    Kalman - Kalman spread, no filter
    Kalman+HMM - Kalman spread, HMM filter
"""

import numpy as np
import pandas as pd

from data.loader import MarketDataLoader
from src.pairs.screening_pipeline import PairScreeningPipeline
from src.pairs.ranking import PairRanker
from src.backtest.multi_pair_portfolio import MultiPairBacktest
from src.backtest.portfolio_weighter import PortfolioWeighter
from src.models.rolling_spread import RollingSpreadModel
from src.models.kalman_spread import KalmanSpreadModel
from src.models.regime import RegimeDetector
from src.evaluation.metrics import PerformanceMetrics
# Import FULL_UNIVERSE and use sector filter if all combinations are wanted
from src.pairs.landscape import TECH_LANDSCAPE, CONSUMER_LANDSCAPE, SECTOR_MAP, FULL_UNIVERSE

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Config
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# Tech universe has weak coint over 2020-2024 due to idiosyncratic
# growth stories. Consumer staples are structurally more stable coint-
# -egrating pairs.
SYMBOLS = TECH_LANDSCAPE + CONSUMER_LANDSCAPE
START = "2020-01-01"
END = "2024-01-01"
TOP_N_PAIRS = 3
ROLLING_WINDOW  = 60
INITIAL_CAPITAL = 100_000
COST_BPS = 0.0005
PVALUE_THRESH = 0.10
TARGET_VOL = 0.01
 
KALMAN_DELTA = 1e-4
KALMAN_INIT = 60
 
HMM_INIT_WINDOW = 120
HMM_TRAIN_WIN = 252
HMM_REFIT = 60
HMM_THRESHOLD = 0.5

MAX_SCALE       = 3.0
WEIGHT_METHOD   = "inv_vol"
COV_WINDOW      = 120
REBAL_EVERY     = 21

# Restrict to within-sector
# Pass None here to revert to unconstrained screening
ACTIVE_SECTOR_MAP = {
    k: v for k, v in SECTOR_MAP.items()
    if k in ("technology", "consumer", "energy", "industrials", "financials", "healthcare")
}

SEPARATOR = "=" * 60
THIN = "-" * 60

def header(title):
    print(f"\n{SEPARATOR}")
    print(f" {title}")
    print(SEPARATOR)

def subheader(title):
    print(f"\n{THIN}")
    print(f" {title}")
    print(THIN)

def print_comparison(label_a, label_b, sum_a, sum_b, ret_a, ret_b, eq_a, eq_b):
    ann_a = ret_a.mean() * 252
    ann_b = ret_b.mean() * 252
    tot_a = (eq_a.iloc[-1] / INITIAL_CAPITAL - 1) * 100
    tot_b = (eq_b.iloc[-1] / INITIAL_CAPITAL - 1) * 100
 
    def delta(b, a, pct=False, higher=True):
        d = (b - a) * (100 if pct else 1)
        tag = "▲" if (d > 0) == higher else "▼"
        sfx = "pp" if pct else ""
        return f"{d:>+.2f}{sfx} {tag}"
 
    print(f"\n  {'Metric':<25} {label_a:>14} {label_b:>14} {'Delta':>12}")
    print(f"  {THIN}")
    print(f"  {'Ann. Return':<25} {ann_a:>13.2%} {ann_b:>13.2%}  "
          f"{delta(ann_b, ann_a, pct=True)}")
    print(f"  {'Total Return':<25} {tot_a:>12.2f}% {tot_b:>12.2f}%  "
          f"{delta(tot_b, tot_a, pct=False)}")
    print(f"  {'Sharpe':<25} {sum_a['sharpe_ratio']:>14.4f} {sum_b['sharpe_ratio']:>14.4f}  "
          f"{delta(sum_b['sharpe_ratio'], sum_a['sharpe_ratio'])}")
    print(f"  {'Max Drawdown':<25} {sum_a['max_drawdown']:>13.2%} {sum_b['max_drawdown']:>13.2%}  "
          f"{delta(sum_b['max_drawdown'], sum_a['max_drawdown'], pct=True, higher=True)}")
    print(f"  {'Win Rate':<25} {sum_a['win_rate']:>13.2%} {sum_b['win_rate']:>13.2%}  "
          f"{delta(sum_b['win_rate'], sum_a['win_rate'], pct=True)}")
    print(f"  {'Profit Factor':<25} {sum_a['profit_factor']:>14.4f} {sum_b['profit_factor']:>14.4f}  "
          f"{delta(sum_b['profit_factor'], sum_a['profit_factor'])}")
    print(f"  {'End Capital':<25} £{eq_a.iloc[-1]:>12,.2f} £{eq_b.iloc[-1]:>12,.2f}")

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Load data
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
header("1. Loading Market Data")

loader = MarketDataLoader()
data = {}
 
for s in SYMBOLS:
    df = loader.load_equity(s, START, END)
    data[s] = df
    print(f"  {s:6s}  {len(df)} bars  "
          f"{df.index[0].date()} → {df.index[-1].date()}")
 
print(f"\n  Universe : {len(SYMBOLS)} symbols")
print(f"  Period   : {START} → {END}")



# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Screen Pairs
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
header("2. Pair screening")
 
pipeline = PairScreeningPipeline(
    pvalue_threshold=PVALUE_THRESH,
    min_half_life=2.0,
    max_half_life=252.0,
    min_correlation=0.5,
)
 
screened = pipeline.run(data, sector_map=ACTIVE_SECTOR_MAP)
 
if screened.empty:
    print("\n  No pairs passed screening. Try relaxing filters or expanding universe.")
    raise SystemExit(1)
 
ranker = PairRanker()
ranked = ranker.rank(screened)
top = ranked.head(TOP_N_PAIRS)
 
subheader(f"Top {TOP_N_PAIRS} pairs selected")
print(top[["pair", "correlation", "pvalue", "half_life", "beta", "score"]].to_string(
    index=False, float_format=lambda x: f"{x:.4f}"
))


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Compute spreads
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
header("3. Computing spreads")
 
kalman_spreads = {}
rolling_spreads = {}
regime_probas = {}
 
kalman_model = KalmanSpreadModel(delta=KALMAN_DELTA, init_window=KALMAN_INIT)
rolling_model = RollingSpreadModel(window=ROLLING_WINDOW)
regime_det = RegimeDetector(
    init_window=HMM_INIT_WINDOW,
    train_window=HMM_TRAIN_WIN,
    refit_every=HMM_REFIT,
    regime_threshold=HMM_THRESHOLD
)
 
subheader("Spread and regime summary per pair")
print(f"\n  {'Pair':<15} {'Model':<12} {'Len':>6} {'Mean':>10} "
      f"{'Std':>10} {'%MR bars':>10}")
print(f"  {THIN}")
 
for pair in top["pair"]:
    a, b = pair.split("-")
    x = data[a]["Close"]
    y = data[b]["Close"]
 
    k_spread, k_beta, _, _ = kalman_model.compute_spread(x, y)
    kalman_spreads[pair] = k_spread
 
    r_spread, _, _ = rolling_model.compute_spread(x, y)
    rolling_spreads[pair] = r_spread
 
    mr_proba = regime_det.walk_forward(k_spread)
    regime_probas[pair] = mr_proba
 
    valid = mr_proba.dropna()
    pct_mr = (valid >= HMM_THRESHOLD).mean()
 
    print(f"  {pair:<15} {'Kalman':<12} {len(k_spread):>6} "
          f"{k_spread.mean():>+10.4f} {k_spread.std():>10.4f} "
          f"{pct_mr:>9.1%}")
    print(f"  {pair:<15} {'Rolling OLS':<12} {len(r_spread):>6} "
          f"{r_spread.mean():>+10.4f} {r_spread.std():>10.4f} {'—':>10}")
    print()


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Run backtest
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
header("4. Running multi-pair backtest")
 
weighter = PortfolioWeighter(
    method=WEIGHT_METHOD,
    cov_window=COV_WINDOW,
    rebal_every=REBAL_EVERY
)
 
bt_baseline = MultiPairBacktest(
    cost=COST_BPS, initial_capital=INITIAL_CAPITAL,
    vol_window=ROLLING_WINDOW, signal_window=ROLLING_WINDOW,
    target_vol=TARGET_VOL,
    max_scale=1.0
)
 
bt_kalman = MultiPairBacktest(
    cost=COST_BPS, initial_capital=INITIAL_CAPITAL,
    vol_window=ROLLING_WINDOW, signal_window=ROLLING_WINDOW,
    target_vol=TARGET_VOL,
    max_scale=1.0
)

bt_kalman_plus = MultiPairBacktest(
    cost=COST_BPS, initial_capital=INITIAL_CAPITAL,
    vol_window=ROLLING_WINDOW, signal_window=ROLLING_WINDOW,
    target_vol=TARGET_VOL,
    max_scale=MAX_SCALE
)
 
print(f"  Baseline  : Rolling OLS | binary ±1  | equal weights")
print(f"  Kalman    : Kalman      | binary ±1  | equal weights")
print(f"  Kalman+ : Kalman      | continuous | {WEIGHT_METHOD} weights")
print(f"\n  max_scale  = {MAX_SCALE}  (Position scales with |z|/entry_z)")
print(f"  weighting  = {WEIGHT_METHOD}  (inv-vol across pairs)")
print(f"  cov_window = {COV_WINDOW} bars  rebal_every = {REBAL_EVERY} bars")


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# 5. Run all backtests
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
header("5. Running backtests")
 
metrics = PerformanceMetrics()
 
print("\n  Running Baseline (Rolling OLS, binary, equal)...")
b_ret, b_eq, b_pnl, b_wts = bt_baseline.run_portfolio(rolling_spreads)

 
print("\n  Running (Kalman, binary, equal)...")
k_ret, k_eq, k_pnl, k_wts = bt_kalman.run_portfolio(kalman_spreads)

 
print("\n  Running (Kalman, continuous, inv-vol)...")
p3_ret, p3_eq, p3_pnl, p3_wts = bt_kalman_plus.run_portfolio(
    kalman_spreads,
    portfolio_weighter=weighter
)
 
b_sum  = metrics.summary(b_ret)
k_sum  = metrics.summary(k_ret)
p3_sum = metrics.summary(p3_ret)
 
subheader("Portfolio weights (last 5 bars)")
print(p3_wts.tail().to_string(float_format=lambda x: f"{x:.4f}"))
 
subheader("Per-pair PnL")
for col in p3_pnl.columns:
    p = p3_pnl[col]
    print(f"  {col:<15}  total=£{p.sum():>+10,.2f}  "
          f"vol=£{p.std():>8,.2f}  active_days={int((p != 0).sum())}")
 
 
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# 6. Performance comparison
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
header("6. Performance comparison")
 
subheader("Kalman vs Baseline")
print_comparison("Baseline", "Kalman", b_sum, k_sum, b_ret, k_ret, b_eq, k_eq)
 
subheader("Kalman+ vs Kalman")
print_comparison("Kalman", "Kalman+", k_sum, p3_sum, k_ret, p3_ret, k_eq, p3_eq)
 
subheader("Kalman+ vs Baseline")
print_comparison("Baseline", "Kalman+", b_sum, p3_sum, b_ret, p3_ret, b_eq, p3_eq)
 
subheader("Quarterly equity curve — all three strategies")
b_qtr  = pd.DataFrame({"eq": b_eq}).resample("QE").last().pct_change()
k_qtr  = pd.DataFrame({"eq": k_eq}).resample("QE").last().pct_change()
p3_qtr = pd.DataFrame({"eq": p3_eq}).resample("QE").last().pct_change()
 
print(f"\n  {'Quarter':<12} {'Baseline':>10} {'Kalman':>10} {'K+':>10}")
print(f"  {THIN}")
for date in b_qtr.index:
    def fmt(v):
        return f"{v['eq']:>+9.2%}" if not pd.isna(v["eq"]) else f"{'—':>10}"
    print(f"  {str(date.date()):<12} "
          f"{fmt(b_qtr.loc[date])} "
          f"{fmt(k_qtr.loc[date])} "
          f"{fmt(p3_qtr.loc[date])}")
 
print(f"\n  {'':12} {'Baseline':>14} {'Kalman':>14} {'K+':>14}")
print(f"  {'End capital':<12} "
      f"£{b_eq.iloc[-1]:>12,.2f} "
      f"£{k_eq.iloc[-1]:>12,.2f} "
      f"£{p3_eq.iloc[-1]:>12,.2f}")
 
print(f"\n{SEPARATOR}")
print("  Pipeline run complete.")
print(SEPARATOR)