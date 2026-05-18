import numpy as np
import pandas as pd

from src.utils.stats import half_life, adf_test




class SpreadDiagnostics:

    def adf_test(self, spread: pd.Series) -> dict:
        """Delegates to utils.stats.adf_test."""
        return adf_test(spread)

    def half_life(self, spread: pd.Series) -> float:
        """Delegates to utils.stats.half_life"""
        return half_life(spread)
    
    def rolling_beta(self, y: pd.Series, x: pd.Series, window: int = 60) -> pd.Series:
        """
        Rolling OLS beta of y ~ x over a fixed lookback window.
        Diagnostics-specific (not shared).
        """
        betas = []

        for i in range(window, len(y)):
            y_slice = y.iloc[i - window:i]
            x_slice = x.iloc[i - window:i]
            beta = np.polyfit(x_slice, y_slice, 1)[0]
            betas.append(beta)
        
        return pd.Series(betas, index=y.index[window:], name="rolling_beta")