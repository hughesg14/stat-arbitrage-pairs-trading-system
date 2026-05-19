import numpy as np
import pandas as pd
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.models.adaptive_thresholds import AdaptiveThresholds
    from src.backtest.portfolio_weighter import PortfolioWeighter

class MultiPairBacktest:
    """
    Multi-pair mean-reversion portfolio backtester.
    """

    def __init__(self,
                 cost: float = 0.0005,
                 initial_capital: float = 100_000,
                 vol_window: int = 60,
                 entry_z: float = 2.0,
                 exit_z: float = 0.5,
                 signal_window: int = 60,
                 target_vol: float = 0.01,
                 regime_threshold: float = 0.5,
                 max_scale: float = 3.0
            ):
        self.cost = cost
        self.initial_capital = initial_capital
        self.vol_window = vol_window
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.signal_window = signal_window
        self.target_vol = target_vol
        self.regime_threshold = regime_threshold
        self.max_scale = max_scale

    # ----------------------------------------------------------------------
    # Signal generation
    # ----------------------------------------------------------------------

    def compute_signals(
        self,
        spread: pd.Series,
        entry_z_series: Optional[pd.Series] = None,
        exit_z_series: Optional[pd.Series] = None
    ) -> pd.Series:
        """
        Generate continuous position signal.
 
        Parameters
        ----------
        spread : spread series
        entry_z_series : optional adaptive entry thresholds.
        exit_z_series : optional adaptive exit thresholds.
        """
        rolling_mean = spread.rolling(self.signal_window).mean()
        rolling_std = spread.rolling(self.signal_window).std()
 
        zscore = (spread - rolling_mean) / rolling_std
        zscore = zscore.fillna(0)
 
        signal = np.zeros(len(spread))
        direction = 0
 
        for t in range(1, len(spread)):
            z = zscore.iloc[t]
 
            # Resolve threshold for this bar
            ez = (float(entry_z_series.iloc[t])
                  if entry_z_series is not None else self.entry_z)
            xz = (float(exit_z_series.iloc[t])
                  if exit_z_series is not None else self.exit_z)
 
            if zscore.iloc[t - 1] == 0 and direction == 0:
                signal[t] = 0.0
                continue

            if direction == 0:
                if z > ez:
                    direction = -1
                    strength = min(abs(z) / ez, self.max_scale)
                    signal[t] = direction * strength
                elif z < -ez:
                    direction = 1
                    strength = min(abs(z) / ez, self.max_scale)
                    signal[t] = direction * strength
                else:
                    signal[t] = 0.0


            else:
                if abs(z) < xz:
                    direction = 0
                    signal[t] = 0.0
                else:
                    strength = min(abs(z) / ez, self.max_scale)
                    signal[t] = direction * strength
 
        return pd.Series(signal, index=spread.index, name="signal")
    
    # ---------------------------------------------------------------
    # Single-pair PnL
    # ---------------------------------------------------------------

    def run_pair(
        self,
        spread: pd.Series,
        capital_per_pair: float,
        regime_proba: Optional[pd.Series] = None,
        adaptive_thresholds: Optional["AdaptiveThresholds"] = None
    ) -> pd.Series:
        """
        Compute per-period dollar PnL for a single spread.
 
        Parameters
        ----------
        spread : spread
        capital_per_pair : dollar capital
        regime_proba : optional P(mean-reverting) gate
        adaptive_thresholds : optional AdaptiveThresholds instance.
                               When provided, computes and uses time-varying
                               entry/exit thresholds scaled by rolling half-life.
        """
        if adaptive_thresholds is not None:
            entry_z_s, exit_z_s, _ = adaptive_thresholds.compute(spread)
        else:
            entry_z_s, exit_z_s = None, None
 
        signal = self.compute_signals(spread, entry_z_s, exit_z_s)
 
        if regime_proba is not None:
            aligned = regime_proba.reindex(signal.index).fillna(0)
            gate = (aligned >= self.regime_threshold).astype(float)
            signal = signal * gate
 
        spread_changes = spread.diff().fillna(0)
 
        spread_vol = (
            spread_changes
            .rolling(self.vol_window)
            .std()
            .shift(1)
        )
 
        target_dollar_vol = self.target_vol * capital_per_pair
        position_size = target_dollar_vol / spread_vol.replace(0, np.nan)
        position_size = position_size.fillna(0)
 
        dollar_pos = (signal * position_size).shift(1).fillna(0)
        pnl = dollar_pos * spread_changes
        turnover = dollar_pos.diff().abs().fillna(0)
        pnl -= self.cost * turnover
 
        return pnl.rename("pnl")
    
    # ------------------------------------------------------------
    # Portfolio combination
    # ------------------------------------------------------------

    def run_portfolio(
        self,
        spreads: dict[str, pd.Series],
        regime_probas: Optional[dict[str, pd.Series]] = None,
        adaptive_thresholds: Optional["AdaptiveThresholds"] = None,
        portfolio_weighter: Optional["PortfolioWeighter"] = None
    ):
        """
        Parameters
        ----------
        spreads : dict pair -> spread Series
        regime_probas : optional dict pair -> P(MR) Series
        adaptive_thresholds : optional single AdaptiveThresholds instance
        portfolio_weighter : optional PortfolioWeighter instance
        
        Returns
        -------
        portfolio_returns, equity_curve, pnl_df, weights_df
        """
        n_pairs = len(spreads)
        capital_per_pair = self.initial_capital / n_pairs
 
        print(f"  Capital per pair : £{capital_per_pair:,.2f}  "
              f"({n_pairs} pairs, target vol {self.target_vol:.1%}/day)")
 
        pnl_dict = {}
        for name, spread in spreads.items():
            rp = regime_probas.get(name) if regime_probas else None
 
            # Resolve adaptive thresholds
            at = (adaptive_thresholds.get(name)
                  if isinstance(adaptive_thresholds, dict)
                  else adaptive_thresholds)
 
            pnl_dict[name] = self.run_pair(spread, capital_per_pair, rp, at)

        pnl_df = pd.concat(pnl_dict, axis=1).fillna(0)

        if portfolio_weighter is not None:
            weights_df = portfolio_weighter.compute_weights(pnl_df)
        else:
            weights_df = pd.DataFrame(
                np.full(pnl_df.shape, 1.0 / n_pairs),
                index=pnl_df.index,
                columns=pnl_df.columns
            )
 
        portfolio_pnl = (pnl_df * weights_df).sum(axis=1)
        portfolio_returns = portfolio_pnl / self.initial_capital
        equity_curve = self.initial_capital * (1 + portfolio_returns).cumprod()
 
        return portfolio_returns, equity_curve, pnl_df, weights_df