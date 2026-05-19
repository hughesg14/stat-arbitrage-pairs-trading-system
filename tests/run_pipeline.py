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
          f"{delta(sum_b['max_drawdown'], sum_a['max_drawdown'], pct=True, higher=False)}")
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
 
bt = MultiPairBacktest(
    cost=COST_BPS,
    initial_capital=INITIAL_CAPITAL,
    vol_window=ROLLING_WINDOW,
    signal_window=ROLLING_WINDOW,
    target_vol=TARGET_VOL,
    regime_threshold=HMM_THRESHOLD,
    max_scale=3.0
)
metrics = PerformanceMetrics()
 
print("\n  Running baseline (Rolling OLS, no regime filter)...")
b_ret, b_eq, b_pnl, _ = bt.run_portfolio(rolling_spreads)
 
print("\n  Running Phase 1 (Kalman, no regime filter)...")
k_ret, k_eq, k_pnl, _ = bt.run_portfolio(kalman_spreads)
 
print("\n  Running Phase 2 (Kalman + HMM regime filter)...")
h_ret, h_eq, h_pnl, _ = bt.run_portfolio(kalman_spreads, regime_probas=regime_probas)
 
b_sum = metrics.summary(b_ret)
k_sum = metrics.summary(k_ret)
h_sum = metrics.summary(h_ret)


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Performance metrics
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
header("5. Performance metrics")
 
subheader("Kalman vs Baseline (Rolling OLS)")
print_comparison("Baseline", "Kalman", b_sum, k_sum, b_ret, k_ret, b_eq, k_eq)
 
subheader("Kalman+HMM vs Kalman")
print_comparison("Kalman", "Kalman+HMM", k_sum, h_sum, k_ret, h_ret, k_eq, h_eq)
 
subheader("Kalman+HMM vs Baseline")
print_comparison("Baseline", "Kalman+HMM", b_sum, h_sum, b_ret, h_ret, b_eq, h_eq)
 
subheader("Quarterly equity curve — all three strategies")
b_qtr = pd.DataFrame({"eq": b_eq}).resample("QE").last().pct_change().rename(columns={"eq": "Baseline"})
k_qtr = pd.DataFrame({"eq": k_eq}).resample("QE").last().pct_change().rename(columns={"eq": "Kalman"})
h_qtr = pd.DataFrame({"eq": h_eq}).resample("QE").last().pct_change().rename(columns={"eq": "K+HMM"})
qtr = pd.concat([b_qtr, k_qtr, h_qtr], axis=1)
 
print(f"\n  {'Quarter':<12} {'Baseline':>10} {'Kalman':>10} {'K+HMM':>10}")
print(f"  {THIN}")
for date, row in qtr.iterrows():
    def fmt(v):
        return f"{v:>+9.2%}" if not pd.isna(v) else f"{'—':>10}"
    print(f"  {str(date.date()):<12} {fmt(row['Baseline'])} {fmt(row['Kalman'])} {fmt(row['K+HMM'])}")
 
print(f"\n  {'':12} {'Baseline':>14} {'Kalman':>14} {'K+HMM':>14}")
print(f"  {'End capital':<12} "
      f"£{b_eq.iloc[-1]:>12,.2f} "
      f"£{k_eq.iloc[-1]:>12,.2f} "
      f"£{h_eq.iloc[-1]:>12,.2f}")
 
print(f"\n{SEPARATOR}")
print("  Pipeline run complete.")
print(SEPARATOR)