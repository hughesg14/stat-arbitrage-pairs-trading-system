import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from src.utils.stats import half_life



class PairScreener:

    def correlation(self, x: pd.Series, y: pd.Series) -> float:
        return x.corr(y)
    
    def cointegration_test(self, x:pd.Series, y: pd.Series) -> dict:
        score, pvalue, _ = coint(y, x)
        return {"score": score, "pvalue": pvalue}
    
    def half_life(self, spread: pd.Series) -> float:
        """Delegates to utils.stats.half_life."""
        return half_life(spread)