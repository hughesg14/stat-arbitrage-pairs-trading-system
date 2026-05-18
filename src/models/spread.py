import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

class SpreadModel:

    def __init__(self):
        self.beta = None
        self.intercept = None
    
    def fit_hedge_ratio(self, y: pd.Series, x: pd.Series):
        """
        Fit the hedge ratio (beta) and intercept unsing OLS.
        Both are stored so the spread is computed as:
            spread = y - (beta * x + intercept)
        """
    
        model = LinearRegression(fit_intercept=True)
        model.fit(x.values.reshape(-1, 1), y.values)

        self.beta = model.coef_[0]
        self.intercept = model.intercept_
        return self.beta, self.intercept
    
    def calculate_spread(self, y: pd.Series, x: pd.Series) -> pd.Series:
        if self.beta is None or self.intercept is None:
            raise ValueError("Model must be fitted before calculating spread.")
        
        spread = y - self.beta * x - self.intercept
        spread.name = "spread"
        return spread
    
    def calculate_zscore(self, spread: pd.Series, window: int = 20) -> pd.Series:
        mean = spread.rolling(window).mean()
        std = spread.rolling(window).std()
        zscore = (spread - mean) / std
        zscore.name = "zscore"
        return zscore
        