import numpy as np
import pandas as pd


class WalkForward:
    """
    Walk-forward hedge ratio estimation and out-of-sample spread construction.
    """

    def __init__(self, window: int = 100, step: int = 20):
        self.window = window
        self.step = step

    def run(self, y: pd.Series, x: pd.Series) -> dict:
        """
        Parameters
        ----------
        y, x : pd.Series - price series with a shared DatetimeIndex

        Returns
        -------
        dict with keys:
            "beta_series" : pd.Series - one beta per training fold, indexed by fold start date
            "intercepts"  : pd.Series - one intercept per fold, same index
            "oos_spread"  : pd.Series - concatenated out-of-sample spread
            "fold_range"  : list of (train_start, train_end, test_end) tuples for inspection
        """
        
        beta_records = []
        intercept_records = []
        oos_pieces = []
        fold_ranges = []

        starts = range(0, len(y) - self.window - self.step, self.step)

        for start in starts:
            train_end = start + self.window
            test_end = train_end + self.step

            y_train = y.iloc[start:train_end]
            x_train = x.iloc[start:train_end]

            x_mean = x_train.mean()
            y_mean = y_train.mean()

            cov = ((x_train - x_mean) * (y_train - y_mean)).mean()
            var = ((x_train - x_mean) ** 2).mean()

            if var == 0:
                continue

            beta = cov / var
            intercept = y_mean - beta * x_mean

            fold_start_date = y.index[start]
            beta_records.append((fold_start_date, beta))
            intercept_records.append((fold_start_date, intercept))

            y_test = y.iloc[train_end:test_end]
            x_test = x.iloc[train_end:test_end]

            oos_spread = y_test - beta * x_test - intercept
            oos_pieces.append(oos_spread)

            fold_ranges.append((
                y.index[start],
                y.index[train_end - 1],
                y.index[test_end - 1]
            ))

        beta_series = pd.Series(
            [v for _, v in beta_records],
            index=[d for d, _ in beta_records],
            name="beta"
        )
        intercept_series = pd.Series(
            [v for _, v in intercept_records],
            index=[d for d, _ in intercept_records],
            name="intercept"
        )
        oos_spread = pd.concat(oos_pieces).sort_index()
        oos_spread.name = "oos_spread"

        return {
            "beta_series": beta_series,
            "intercepts": intercept_series,
            "oos_spread": oos_spread,
            "fold_ranges": fold_ranges
        }