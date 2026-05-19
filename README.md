# Statistical Arbitrage Pairs Trading System

A modular quantitative research framework implementing a full pairs trading pipeline. Utilises
cointegration-based pair selection through Kalman filter hedge ratio estimation, signal generation
and multi-pair portfolio construction with realistic backtesting assumptions.

> **Status:** Initial project idea complete. Additional work would focus on execution realism and
> walk-forward validation with further possibilities in future.

---

## Overview

This project implements a classical stat-arb strategy grounded in cointegration theory and Ornstein-
Uhlenbeck (OU) mean-reversion. The pipeline is designed with strict separation between data, statistical
models, signal generation and backtesting, with consistent care to eliminate look-ahead bias.

**Strategy summary:** pairs of equities are selected by cointegration test. The hedge ratios are then estimated
continuously by a Kalman filter state-space model, and mean-reversion signals are generated from the
z-score of the resulting spread. A multi-pair portfolio is constructed using target volatility position
sizing and inverse-volatility weighting.

**Results (in-sample, 2020-2024, consumer staples universe):**

| Configuration | Sharpe | Ann. Return | Max Drawdown | End Capital |
|---|---|---|---|---|
| Baseline (Rolling OLS, binary) | 1.66 | 3.16% | -1.87% | £112,510 |
| Kalman filter | 3.48 | 5.65% | -0.34% | £125,242 |
| Kalman + continuous sizing + inv-vol | 2.91 | 7.75% | -0.65% | £136,049 |

> CAUTION: These are in-sample figures. Out-of-sample walk-forward validation is in progress.
> Expect Sharpe compression once execution costs and slippage are fully modelled.

---

## Mathematical Framework

The strategy rests on three statistical foundations. A full derivation is available in [REPORT 
IN PROGRESS].

### Cointegration and spread construction

Two assets $y_t$ and $x_t$ are said to be _cointegrated_ if $x_t$ and $y_t$ are $I(1)$ series
and there exists $\beta$ such that

$$u_t = y_t - \beta x_t - \alpha \sim I(0) ,$$

where $I(d)$ is an integrated time series of order $d$, and $\alpha$ is the constant intercept.
Pairs are screened according to the Engle-Granger two-step procedure with Augmented Dickey-Fuller (ADF) stationarity testing.
Sector constraints are imposed to eliminate spurious corss-sector cointegration driven by
shared macro beta.

### Kalman filter hedge ratio

The hedge ratio $\beta_t$ is modelled as a latent state evolving via random walk:

$$y_t = H_t\theta_t + \varepsilon_t \qquad \varepsilon_t \sim \mathcal{N}(0, R) ,$$
$$\theta_t = \theta_{t-1} + \eta_t \qquad \eta_t \sim \mathcal{N}(0, Q) ,$$

where $\theta_t = [\beta_t, \alpha_t]^\top$ and $H_t = [x_t, 1]$. The process noise covariance is
parametrised by $Q = \frac{\delta}{1- \delta}I$, where $\delta$ controls the rate of beta drift.
The Kalman filter provides the optimal linear estimate $\hat{\theta}_{t|t}$ along with a posterior
variance on $\beta_t$.

### Mean-reversion signal

The spread $u_t = y_t - \hat{\beta}_t x_t - \hat{\alpha}_t$ is assumed to follow an OU process:

$$du_t = -\kappa u_t dt + \sigma dW_t ,$$

with half-life $\tau_{1/2} = \ln(2)/\kappa$ estimated by OLS of the discrete approximation $\Delta u_t = \lambda u_{t-1} + \varepsilon_t$.
Entry and exit signals are generated from the rolling z-score, with position size scaling continuously
as $\min(|z_t|/z_{\text{entry}}, s_{\max})$.

---

## Architecture

```
stat_arbitrage/
│
├── data/
│   └── loader.py                  # yfinance data loader with cleaning
│
├── src/
│   ├── pairs/
│   │   ├── screener.py            # Correlation, cointegration, half-life tests
│   │   ├── screening_pipeline.py  # End-to-end pair screening with sector constraints
│   │   ├── ranking.py             # Z-score normalised composite pair scoring
│   │   ├── landscape.py           # Sector-constrained trading universe
│   │   └── walk_forward.py        # Walk-forward hedge ratio estimation
│   │
│   ├── models/
│   │   ├── spread.py              # Static OLS spread (intercept-corrected)
│   │   ├── rolling_spread.py      # Rolling OLS spread model
│   │   ├── kalman_spread.py       # Kalman filter hedge ratio
│   │   ├── regime.py              # HMM regime detector
│   │   └── adaptive_thresholds.py # Half-life-scaled z-score thresholds
│   │
│   ├── backtest/
│   │   ├── engine.py              # Single-pair backtester (look-ahead corrected)
│   │   ├── multi_pair_portfolio.py# Multi-pair portfolio with continuous sizing
│   │   └── portfolio_weighter.py  # Equal / inv-vol / min-var weighting
│   │
│   ├── evaluation/
│   │   └── metrics.py             # Sharpe, max drawdown, win rate, profit factor
│   │
│   └── utils/
│       └── stats.py               # Shared: half_life, adf_test, zscore_normalize
│
├── tests/
│   └── run_pipeline.py            # End-to-end integration runner
│
└── report/
    └── report.pdf                 # Mathematical derivations (in progress)
```

---

## Design Decisions

### Look-ahead bias elimination

Look-ahead bias was one of the most important considerations in this project. Corrections include:

- **Spread normalisation** (`engine.py`): original code divided returns by full-series
  standard deviation. Replaced with rolling std estimated on past data only.
- **Portfolio vol weighting** (`multi_pair_portfolio.py`): original inverse-vol weights
  used full-series PnL std. Replaced with expanding-window std with combined
  warm-up (`signal_window + vol_window`) to avoid estimating vol from a window of
  all-zero PnL.
- **Walk-forward spreads** (`walk_forward.py`): out-of-sample spreads now returned
  as index-aligned `pd.Series` rather than unindexed Python lists, preventing silent index
  misalignment.
- **Intercept in spread** (`spread.py`, `rolling_spread.py`): original code dropped the OLS
  intercept, producing systematically non-zero-mean spreads that biased z-scores.

### Kalman filter parametrisation

The process noise parameter $\delta = 10^{-4}$ was chosen to allow meaningful beta drift
over weeks-to-months while resisting daily noise. The filter is initialised via OLS on the
first `init_window=60` bars to provide a warm start rather than a diffuse prior.

### Sector constraints

Cross-sector pair screening was disabled by enforcing pairs to come from the same sector via `SECTOR_MAP`.
Cross-sector cointegration (e.g. AAPL-CL) is frequently spurious, driven by shared macro trends
rather than structural business relationships and fails out-of-sample.

### Continuous position sizing

Position signals are continuous in $[-s_{\max}, s_{\max}]$ with $s_{\max} = 3$:

$$\text{signal}_t = \text{sign}(z_t) \cdot \min\left(\frac{|
z_t|}{z_{\text{entry}}}, s_{\max}\right)$$

Direction is locked at entry' magnitude is updated each bar so positions taper naturally as the
spread mean-reverts, rather than holding at full size until a hard exit threshold.

---

## Installation

```bash
git clone https://github.com/hughesg14/stat-arbitrage-pairs-trading-system
python -m venv venv
source venv/bin/activate  # Windows: venv/Scripts/activate
pip install -r requirements.txt
```

**Requirements:**
```
numpy
pandas
scipy
scikit-learn
statsmodels
yfinance
hmmlearn
```

---

## Usage

### Run the full pipeline

```bash
python -m tests.run_pipeline
```

This screens pairs from the configured universe, fits Kalman spreads, runs all three backtest
configurations (baseline, Kalman, Kalman+), and prints the comparison table.

### Configuration

Key parameters in `run_pipeline.py`:

```python
SYMBOLS        = TECH_LANDSCAPE + CONSUMER_LANDSCAPE  # trading universe
START, END     = "2020-01-01", "2024-01-01"           # backtest period
TOP_N_PAIRS    = 3                                     # pairs in portfolio
TARGET_VOL     = 0.01                                  # 1% daily vol per pair
MAX_SCALE      = 3.0                                   # continuous sizing cap
WEIGHT_METHOD  = "inv_vol"                             # portfolio weighting
KALMAN_DELTA   = 1e-4                                  # beta drift parameter
```

---

## Results Discussion

### Kalman filter hedge ratio

Replacing rolling OLS with the Kalman filter improved Sharpe from 1.66 to 3.48.
The primary mechanism is spread quality: the Kalman spread has a mean closer to 0 and lower standard
deviation than the rolling OLS spread, since the adaptive beta removes the level-bias that
rolling OLS accumulates during periods of hedge ratio drift.

### Regime detection and adaptive thresholds

A 2-state Gaussian HMM was fitted on variance ratio features to classify the spread as mean-reverting
or trending. On structurally stable consumer stapple pairs, the HMM filter reduced returns without
improving risk-adjusted metrics. The Kalman filter's implicit adaptivity already handles much of the
regime risk for these pairs. The module is retained as optional and is expected to add value on less
stable pair universes (e.g. tech sector during momentum regimes).

### Portfolio construction

Continuous position sizing increased annualised return from 5.65% to 7.75% at the cost of a
modest Sharpe reduction (3.48 -> 2.91). Inverse-volatility weighting outperformed
minimum-variance weighting on this universe due to low inter-pair correlations (0.04–0.21):
with a near-diagonal covariance matrix, matrix inversion amplifies estimation noise rather
than capturing correlation structure. Minimum-variance weighting is expected to outperform on
a larger, more diverse universe.

## Future Directions/Roadmap

- [x] Kalman filter hedge ratios
- [x] HMM regime detection, adaptive thresholds
- [x] Continuous position sizing, portfolio weighting
- [ ] Execution realism (slippage model, borrow cost model)
- [ ] Walk-forward validation, parameter sensitivity, synthetic benchmark
- [ ] Paper trading integration

---

## Disclaimer

This project is for research and educational purposes only. Past backtest performance
is not indicative of future results. In-sample Sharpe ratios will compress once execution
costs, slippage, and borrow costs are fully modelled. No investment advice is implied or
intended.
