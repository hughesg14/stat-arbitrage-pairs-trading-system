import numpy as np
import pandas as pd

class PerformanceMetrics:


    def sharpe_ratio(self, returns: pd.Series, periods=252):
        mean = returns.mean()
        std = returns.std()

        if std == 0:
            return 0
        
        return (mean / std) * np.sqrt(periods)
    
    def max_drawdown(self, returns: pd.Series):
        equity = (1 + returns).cumprod()
        peak = equity.cummax()
        drawdown = (equity - peak) / peak

        return drawdown.min()
    
    def win_rate(self, returns: pd.Series):
        return (returns > 0).mean()
    
    def profit_factor(self, returns: pd.Series):
        gains = returns[returns > 0].sum()
        losses = -returns[returns < 0].sum()

        if losses == 0:
            return np.inf
        
        return gains / losses
    
    def summary(self, returns: pd.Series):
        return {
            "sharpe_ratio": self.sharpe_ratio(returns),
            "max_drawdown": self.max_drawdown(returns),
            "win_rate": self.win_rate(returns),
            "profit_factor": self.profit_factor(returns)
        }