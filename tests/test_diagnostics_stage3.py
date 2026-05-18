"""
Stage 3 Diagnostics
====================
Tests:
  1. utils/stats.py  — half_life and adf_test produce consistent results
                       with the old screener/diagnostics implementations
  2. ranking.py      — z-score normalised scores are scale-invariant,
                       correctly ordered, and weights are configurable
  3. Integration     — screener and diagnostics both delegate to utils.stats
"""
 
import numpy as np
import pandas as pd
 
from src.utils.stats import half_life, adf_test, zscore_normalize
from src.pairs.screener import PairScreener
from src.models.diagnostics import SpreadDiagnostics
from src.pairs.ranking import PairRanker
 
np.random.seed(42)
SEPARATOR = "-" * 60
 
 
def section(title):
    print(f"\n{SEPARATOR}")
    print(f"  {title}")
    print(SEPARATOR)

# --------------
# Synthetic data
# --------------

dates = pd.date_range("2020-01-01", periods=500, freq="B")
n = len(dates)
rng = np.random.default_rng(0)
 
# A stationary spread (fast mean-reverting)
fast_spread = pd.Series(
    rng.standard_normal(n) * 0.5,
    index=dates,
    name="fast_spread",
)
 
# A slower mean-reverting spread (AR(1) with phi=0.95)
slow_spread = pd.Series(index=dates, dtype=float, name="slow_spread")
slow_spread.iloc[0] = 0.0
for i in range(1, n):
    slow_spread.iloc[i] = 0.95 * slow_spread.iloc[i - 1] + rng.standard_normal()

# ------------------------------------------
# TEST - utils/stats: half_life and adf_test
# ------------------------------------------
section("TEST — utils/stats: half_life and adf_test")
 
hl_fast = half_life(fast_spread)
hl_slow = half_life(slow_spread)
 
print(f"  Fast spread half-life : {hl_fast:.2f} bars  (expected: <10)")
print(f"  Slow spread half-life : {hl_slow:.2f} bars  (expected: ~13, AR phi=0.95)")
 
adf_fast = adf_test(fast_spread)
adf_slow = adf_test(slow_spread)
 
print(f"\n  Fast spread ADF p-value : {adf_fast['p_value']:.4f}  (expected: <0.01)")
print(f"  Slow spread ADF p-value : {adf_slow['p_value']:.4f}  (expected: <0.05)")
print(f"  Fast stationary         : {adf_fast['stationary']}")
print(f"  Slow stationary         : {adf_slow['stationary']}")
 
hl_order_ok = hl_fast < hl_slow
fast_stationary = adf_fast["stationary"]
slow_stationary = adf_slow["stationary"]
 
print(f"\n  [{'PASS' if hl_order_ok else 'FAIL'}] Fast spread has shorter half-life than slow")
print(f"  [{'PASS' if fast_stationary else 'FAIL'}] Fast spread correctly identified as stationary")
print(f"  [{'PASS' if slow_stationary else 'FAIL'}] Slow spread correctly identified as stationary")


# --------------------------------------------------------------------
# TEST - Integration: screener and diagnostics delegate to utils.stats
# --------------------------------------------------------------------
section("TEST — Integration: screener and diagnostics agree with utils.stats")
 
screener = PairScreener()
diag = SpreadDiagnostics()
 
hl_screener = screener.half_life(fast_spread)
hl_diag = diag.half_life(fast_spread)
hl_utils = half_life(fast_spread)
 
adf_diag = diag.adf_test(fast_spread)
 
print(f"  utils.half_life   : {hl_utils:.6f}")
print(f"  screener.half_life: {hl_screener:.6f}")
print(f"  diag.half_life    : {hl_diag:.6f}")
print(f"  diag.adf p-value  : {adf_diag['p_value']:.6f}")
 
all_agree = (
    abs(hl_utils - hl_screener) < 1e-10
    and abs(hl_utils - hl_diag) < 1e-10
)
adf_consistent = abs(adf_diag["p_value"] - adf_fast["p_value"]) < 1e-10
 
print(f"\n  [{'PASS' if all_agree else 'FAIL'}] All three half_life implementations agree exactly")
print(f"  [{'PASS' if adf_consistent else 'FAIL'}] Diagnostics adf_test agrees with utils.adf_test")


# ---------------------------------------------
# TEST - PairRanker: z-score normalized scoring
# ---------------------------------------------
section("TEST 3 — PairRanker: scoring and scale invariance")
 
# Build a synthetic candidate DataFrame with clear ordering
# pair_A: excellent — high corr, low pvalue, low hl, beta near 1
# pair_B: moderate
# pair_C: poor — low corr, high pvalue, high hl, beta far from 1
candidates = pd.DataFrame([
    {"pair": "A-B", "correlation": 0.95, "pvalue": 0.01, "half_life": 8.0,  "beta": 1.05},
    {"pair": "C-D", "correlation": 0.75, "pvalue": 0.03, "half_life": 30.0, "beta": 1.30},
    {"pair": "E-F", "correlation": 0.55, "pvalue": 0.04, "half_life": 90.0, "beta": 2.10},
])
 
ranker = PairRanker()
ranked = ranker.rank(candidates)
 
print(f"  Ranked pairs (best to worst):")
print(ranked[["pair", "correlation", "pvalue", "half_life", "beta", "score"]].to_string(index=False))
 
# Best pair should be A-B, worst should be E-F
top_pair_ok = ranked.iloc[0]["pair"] == "A-B"
bottom_pair_ok = ranked.iloc[-1]["pair"] == "E-F"
scores_descending = (ranked["score"].diff().dropna() <= 0).all()
 
print(f"\n  [{'PASS' if top_pair_ok else 'FAIL'}] Best pair (A-B) ranked first")
print(f"  [{'PASS' if bottom_pair_ok else 'FAIL'}] Worst pair (E-F) ranked last")
print(f"  [{'PASS' if scores_descending else 'FAIL'}] Scores are strictly descending")
 
# Scale invariance: multiplying half_life by 100 should not change ranking
candidates_rescaled = candidates.copy()
candidates_rescaled["half_life"] *= 100
 
ranked_rescaled = ranker.rank(candidates_rescaled)
same_order = (ranked_rescaled["pair"].values == ranked["pair"].values).all()
 
print(f"  [{'PASS' if same_order else 'FAIL'}] Ranking order unchanged after 100x rescaling of half_life")
 
fast_hl_ranker = PairRanker(weights={
    "correlation": 0.5,
    "pvalue": 0.5,
    "half_life": 3.0,
    "beta_penalty": 0.5,
})
ranked_fast = fast_hl_ranker.rank(candidates)
print(f"\n  With heavy half_life weight, top pair: {ranked_fast.iloc[0]['pair']}  (expected: A-B)")
custom_weight_ok = ranked_fast.iloc[0]["pair"] == "A-B"
print(f"  [{'PASS' if custom_weight_ok else 'FAIL'}] Custom weights produce valid ranking")
 
print(f"\n{SEPARATOR}")
print("  Stage 3 diagnostics complete.")
print(SEPARATOR)