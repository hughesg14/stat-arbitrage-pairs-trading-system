import numpy as np
import pandas as pd
from typing import Optional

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
                 regime_threshold: float = 0.6
            ):
        self.cost = cost
        self.initial_capital = initial_capital
        self.vol_window = vol_window
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.signal_window = signal_window
        self.target_vol = target_vol
        self.regime_threshold = regime_threshold

    # ----------------------------------------------------------------------
    # Signal generation
    # ----------------------------------------------------------------------

    def compute_signals(self, spread: pd.Series) -> pd.Series:
        """
        Generate position series from a spread using rolling z-score.
        Position is carried forward (hold) when between entry and exit thresholds.
        """

        rolling_mean = spread.rolling(self.signal_window).mean()
        rolling_std = spread.rolling(self.signal_window).std()

        zscore = (spread - rolling_mean) / rolling_std
        zscore = zscore.fillna(0)

        position = np.zeros(len(spread))

        for t in range(1, len(spread)):
            z = zscore.iloc[t]

            if zscore.iloc[t - 1] == 0 and position[t - 1] == 0:
                position[t] = 0
            elif position[t - 1] == 0:
                if z > self.entry_z:
                    position[t] = -1
                elif z < -self.entry_z:
                    position[t] = 1
                else:
                    position[t] = 0
            elif abs(z) < self.exit_z:
                position[t] = 0        # exit: mean-reversion complete
            else:
                position[t] = position[t -1]    # hold
        
        return pd.Series(position, index=spread.index, name="position")

    # ---------------------------------------------------------------
    # Single-pair PnL
    # ---------------------------------------------------------------

    def run_pair(
            self,
            spread: pd.Series,
            capital_per_pair: float,
            regime_proba: Optional[pd.Series] = None
        ) -> pd.Series:
        """
        Compute per-period dollar PnL for a single spread, sized to
        target a fized daily dollar volatility.

        Parameters
        ----------
        spread           : spread series (y - beta*x - intercept)
        capital_per_pair : dollar capital allocated to this pair
        regime_proba : optional P(mean-reverting) Series.
                        Positions are gated when provided.
        
        Returns
        -------
        pd.Series - daily dollar PnL, scaled to capital
        """
        signal = self.compute_signals(spread)

        if regime_proba is not None:
            aligned = regime_proba.reindex(signal.index).fillna(0)
            gate = (aligned >= self.regime_threshold).astype(int)
            signal = signal * gate

        spread_changes = spread.diff().fillna(0)

        # Rolling vol of spread changes, estimated using past data
        spread_vol = (
            spread_changes.rolling(self.vol_window)
            .std()
            .shift(1)
        )

        # Target daily dollar vol for this pair
        target_dollar_vol = self.target_vol * capital_per_pair

        # Position size scales +- 1 signal into dollar normal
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
            regime_probas: Optional[dict[str, pd.Series]] = None
        ):
        """
        Combine per-pair dollar PnL into a portfolio equity curve.
 
        Returns
        -------
        portfolio_returns : pd.Series  — fractional returns vs initial_capital
        equity_curve      : pd.Series  — dollar equity curve
        pnl_df            : pd.DataFrame — individual pair dollar PnL columns
        allocation        : dict - capital allocated per pair
        """
        n_pairs = len(spreads)
        capital_per_pair = self.initial_capital / n_pairs

        allocation = {name: capital_per_pair for name in spreads}

        print(f"  Capital per pair : £{capital_per_pair:,.2f}  "
              f"({n_pairs} pairs, target vol {self.target_vol:.1%}/day)")

        pnl_dict = {}
        for name, spread in spreads.items():
            rp = regime_probas.get(name) if regime_probas else None
            pnl_dict[name] = self.run_pair(spread, capital_per_pair, rp)

        pnl_df = pd.concat(pnl_dict, axis=1).fillna(0)
 
        # Portfolio PnL = sum of dollar PnLs (all on same scale)
        portfolio_pnl = pnl_df.sum(axis=1)
 
        # Fractional returns and equity curve
        portfolio_returns = portfolio_pnl / self.initial_capital
        equity_curve = self.initial_capital * (1 + portfolio_returns).cumprod()
 
        return portfolio_returns, equity_curve, pnl_df, allocation