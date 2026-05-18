"""
End-to-end integration runner for the stat-arb pipeline.

Stages:
    1. Load market data
    2. Screen within-sector pairs only
    3. Rank filtered pairs
    4. Compute rolling spreads for top N pairs
    5. Backtest with target-vol position sizing
    6. Report performance metrics and equity curve summary
"""

import numpy as np
import pandas as pd

from data.loader import MarketDataLoader
from src.pairs.screening_pipeline import PairScreeningPipeline
from src.pairs.ranking import PairRanker
from src.backtest.multi_pair_portfolio import MultiPairBacktest
from src.models.rolling_spread import RollingSpreadModel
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
ROLLING_WINDOW = 60
INITIAL_CAPITAL = 100_000
COST_BPS = 0.0005
PVALUE_THRESH = 0.10      # relaxed from 0.05 - justified by low test power
                            # at ~1000 bars (known Engle-Granger limitation)
TARGET_VOL = 0.01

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
 
n_candidates = sum(
    len(list(__import__('itertools').combinations(
        [t for t in tickers if t in data], 2
    )))
    for tickers in ACTIVE_SECTOR_MAP.values()
)
 
print(f"\n  Universe : {len(SYMBOLS)} symbols")
print(f"  Period   : {START} → {END}")
print(f"  Sectors  : {list(ACTIVE_SECTOR_MAP.keys())}")
print(f"  Pairs    : {n_candidates} within-sector candidates")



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
 
subheader("All pairs passing filters")
print(screened[["pair", "correlation", "pvalue", "half_life", "beta"]].to_string(
    index=False, float_format=lambda x: f"{x:.4f}"
))



# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Rank Pairs
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
header("3. Ranking pairs")
 
ranker = PairRanker()
ranked = ranker.rank(screened)
 
subheader(f"Top {TOP_N_PAIRS} pairs selected")
top = ranked.head(TOP_N_PAIRS)
print(top[["pair", "correlation", "pvalue", "half_life", "beta", "score"]].to_string(
    index=False, float_format=lambda x: f"{x:.4f}"
))


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Compute rolling spreads
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
header("4. Computing rolling spreads")
 
spreads = {}
 
for pair in top["pair"]:
    a, b = pair.split("-")
    x = data[a]["Close"]
    y = data[b]["Close"]
 
    model = RollingSpreadModel(window=ROLLING_WINDOW)
    spread, beta_series, intercept_series = model.compute_spread(x, y)
    spreads[pair] = spread
 
    print(f"  {pair:15s}  length={len(spread)}  "
          f"mean={spread.mean():+.4f}  std={spread.std():.4f}  "
          f"beta_mean={beta_series.mean():.4f}") 


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Run backtest
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
header("5. Running multi-pair backtest")
 
bt = MultiPairBacktest(
    cost=COST_BPS,
    initial_capital=INITIAL_CAPITAL,
    vol_window=ROLLING_WINDOW,
    signal_window=ROLLING_WINDOW,
    target_vol=TARGET_VOL,
)
 
portfolio_returns, equity_curve, pnl_df, allocation = bt.run_portfolio(spreads)
 
subheader("Per-pair PnL summary")
for col in pnl_df.columns:
    pair_pnl = pnl_df[col]
    print(f"  {col:15s}  "
          f"total_pnl=£{pair_pnl.sum():>+10,.2f}  "
          f"daily_vol=£{pair_pnl.std():>8,.2f}  "
          f"active_days={int((pair_pnl != 0).sum())}")


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Performance metrics
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
header("6. Performance metrics")
 
metrics      = PerformanceMetrics()
summary      = metrics.summary(portfolio_returns)
ann_return   = portfolio_returns.mean() * 252
total_return = (equity_curve.iloc[-1] / INITIAL_CAPITAL - 1) * 100
 
print(f"\n  {'Metric':<25} {'Value':>12}")
print(f"  {THIN}")
print(f"  {'Annualised Return':<25} {ann_return:>11.2%}")
print(f"  {'Total Return':<25} {total_return:>11.2f}%")
print(f"  {'Sharpe Ratio':<25} {summary['sharpe_ratio']:>12.4f}")
print(f"  {'Max Drawdown':<25} {summary['max_drawdown']:>11.2%}")
print(f"  {'Win Rate':<25} {summary['win_rate']:>11.2%}")
print(f"  {'Profit Factor':<25} {summary['profit_factor']:>12.4f}")
 
subheader("Quarterly equity curve")
curve_summary = pd.DataFrame({"equity": equity_curve}).resample("QE").last()
curve_summary["qtr_return"] = curve_summary["equity"].pct_change()
 
print(f"\n  {'Quarter':<12} {'Equity':>12} {'Qtr Return':>12}")
print(f"  {THIN}")
for date, row in curve_summary.iterrows():
    qtr_str = (f"{row['qtr_return']:>+11.2%}"
               if not pd.isna(row["qtr_return"]) else f"{'—':>12}")
    print(f"  {str(date.date()):<12} £{row['equity']:>10,.2f} {qtr_str}")
 
print(f"\n  Start capital : £{INITIAL_CAPITAL:>10,.2f}")
print(f"  End capital   : £{equity_curve.iloc[-1]:>10,.2f}")
print(f"  Peak capital  : £{equity_curve.max():>10,.2f}")
print(f"  Trough capital: £{equity_curve.min():>10,.2f}")
 
print(f"\n{SEPARATOR}")
print("  Pipeline run complete.")
print(SEPARATOR)