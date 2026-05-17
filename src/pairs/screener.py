import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint
from statsmodels.api import OLS, add_constant

class PairScreener:

    def correlation(self, x: pd.Series, y: pd.Series):
        return float(x.corr(y))
    
    def cointegration_test(self, x:pd.Series, y: pd.Series):

        score, pvalue, _ = coint(y, x)

        return {
            'score': score,
            'pvalue': pvalue
        }
    
    def half_life(self, spread: pd.Series):

        spread_lag = spread.shift(1).dropna()

        delta = spread.diff().dropna()

        spread_lag = spread_lag.loc[delta.index]

        model = OLS(delta, add_constant(spread_lag)).fit()

        lambda_ = model.params.iloc[1]

        if lambda_ >= 0:
            return np.inf
        
        return -np.log(2) / lambda_