"""
Rolling portfolio weight estimation from pair PnL history.

Parameters
----------
method : "equal", "inv_vol", or "min_var"
cov_window : minimum PnL history (bars) before weights
rebal_every : bars between rebalances
regularization: diagonal regularization
"""

import numpy as np
import pandas as pd


class PortfolioWeighter:

    VALID_METHODS = ("equal", "inv_vol", "min_var")

    def __init__(
        self,
        method: str = "min_var",
        cov_window: int = 120,
        rebal_every: int = 21,
        regularization: float = 1e-6
    ):
        if method not in self.VALID_METHODS:
            raise ValueError(f"method must be one of {self.VALID_METHODS}")

        self.method = method
        self.cov_window = cov_window
        self.rebal_every = rebal_every
        self.regularization = regularization

    def _equal(self, n: int, cols: pd.Index) -> np.ndarray:
        return np.ones(n) / n

    def _inv_vol(self, history: pd.DataFrame) -> np.ndarray:
        """
        Inverse-volatility weights.
        Accounts for pair-level volatility but ignores correlations.
        """
        vols = history.std().replace(0, np.nan)
        inv = 1.0 / vols
        w = inv / inv.sum()

        if w.isna().any():
            return self._equal(len(cols := history.columns), cols)

        return w.values

    def _min_var(self, history: pd.DataFrame) -> np.ndarray:
        """
        Minimum-variance weights
        """
        n = history.shape[1]
        cov = history.cov().values

        # Diagonal regularisation for numerical stability
        cov_reg = cov + self.regularization * np.eye(n)
        ones = np.ones(n)

        try:
            cov_inv = np.linalg.inv(cov_reg)
        except np.linalg.LinAlgError:
            return self._equal(n, history.columns)

        w = cov_inv @ ones
        w_sum = w.sum()

        if w_sum <= 0:
            return self._equal(n, history.columns)

        w = w / w_sum

        # Long-only constraint
        if (w < 0).any():
            w = np.maximum(w, 0.0)
            w_sum = w.sum()
            if w_sum == 0:
                return self._equal(n, history.columns)
            w = w / w_sum

        return w

    # ------------------------------------------------------------------
    # Main interface
    # ------------------------------------------------------------------

    def compute_weights(self, pnl_df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute rolling portfolio weights from pair PnL history.

        Parameters
        ----------
        pnl_df : pd.DataFrame — daily pair PnL

        Returns
        -------
        pd.DataFrame — weights, same shape as pnl_df.
                        Each row sums to 1.0.
                        Equal weights used during warm-up period.
        """
        n, k = pnl_df.shape
        cols = pnl_df.columns
        weights = np.full((n, k), 1.0 / k)     # default: equal

        if self.method == "equal":
            return pd.DataFrame(weights, index=pnl_df.index, columns=cols)

        for t in range(self.cov_window, n, self.rebal_every):
            history = pnl_df.iloc[:t]

            if self.method == "inv_vol":
                w = self._inv_vol(history)
            else:
                w = self._min_var(history)

            end = min(t + self.rebal_every, n)
            weights[t:end] = w

        return pd.DataFrame(weights, index=pnl_df.index, columns=cols)