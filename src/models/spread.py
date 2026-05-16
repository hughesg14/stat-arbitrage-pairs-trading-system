import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

class SpreadModel:

    def __init__(self):
        self.beta = None
    
    def fit_hedge_ratio(self, y: pd.Series, x: pd.Series):
        """
        Fit the hedge ratio (beta) using linear regression
        """
    
        model = LinearRegression()
        model.fit(x.values.reshape(-1, 1), y.values)

        self.beta = model.coef_[0]
        return self.beta
    
    def calculate_spread(self, y: pd.Series, x: pd.Series) -> pd.Series:
        if self.beta is None:
            raise ValueError("Model must be fitted before calculating spread.")
        
        return y - self.beta * x
    
    def calculate_zscore(self, spread: pd.Series, window: int = 20) -> pd.Series:
        mean = spread.rolling(window).mean()
        std = spread.rolling(window).std()

        return (spread - mean) / std
        