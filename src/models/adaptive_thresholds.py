"""
Time-varying entry and exit z-score thresholds based on rolling half-life.
"""

import numpy as np
import pandas as pd


class AdaptiveThresholds:

    def __init__(
            self,
            base_entry: float = 2.0,
            base_exit: float = 0.5,
            reference_hl: float = 21.0,
            hl_window: int = 60,
            min_entry: float = 1.0,
            max_entry: float = 4.0,
            min_exit: float = 0.2,
            max_exit: float = 1.5
    ):
        """
        Parameters
        ----------
        base_entry : entry threshold
        base_exit : exit threshold
        reference_hl : half-life (days) at base thresholds
        hl_window : rollign window for half-life estimation
        min_entry : lower clip (entry)
        max_entry : upper clip (entry)
        min_exit : lower clip (exit)
        max_exit : upper clip (exit)
        """
        self.base_entry = base_entry
        self.base_exit = base_exit
        self.reference_hl = reference_hl
        self.hl_window = hl_window
        self.min_entry = min_entry
        self.max_entry = max_entry
        self.min_exit = min_exit
        self.max_exit = max_exit


    def rolling_half_life(self, spread: pd.Series) -> pd.Series:
        """
        Estimate hl at each bar.

        Returns
        -------
        pd.Series - half-life in bars, clipped to [2, 252].
        """
        n = len(spread)
        half_lives = np.full(n, self.reference_hl)
        s_vals = spread.values

        for i in range(self.hl_window, n):
            s_win = s_vals[i - self.hl_window:i]
            delta = np.diff(s_win)
            lagged = s_win[:-1]

            if len(delta) < 10 or lagged.std() == 0:
                half_lives[i] = self.reference_hl
                continue

            beta = np.polyfit(lagged, delta, 1)[0]

            if beta >= 0:
                half_lives[i] = min(self.reference_hl * 2, 252)
            else:
                hl = -np.log(2) / beta
                half_lives[i] = float(np.clip(hl, 2.0, 252.0))
        
        return pd.Series(half_lives, index=spread.index, name="half_life")
    


    def compute(
            self, spread: pd.Series
    ) -> tuple[pd.Series, pd.Series, pd.Series]:
        """
        Compute adaptive entry and exit z-score thresholds.

        Returns
        -------
        entry_z : pd.Series - adaptive entry threshold
        exit_z : pd.Series - adaptive exit threshold
        half_life : pd.Series - rolling half-life
        """
        hl = self.rolling_half_life(spread)

        scale = np.sqrt(hl / self.reference_hl)

        entry_z = (self.base_entry * scale).clip(self.min_entry, self.max_entry)
        exit_z = (self.base_exit * scale).clip(self.min_exit, self.max_exit)

        entry_z.name = "entry_z"
        exit_z.name = "exit_z"

        return entry_z, exit_z, hl

