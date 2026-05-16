import pandas as pd
import numpy as np

class ReturnsCalculator:

    def compute_log_returns(self, df: pd.DataFrame, price_col: str = "Close") -> pd.DataFrame:
        """
        Compute log returns for a given price column in the dataframe.
        """

        if price_col not in df.columns:
            raise ValueError(f"Price column '{price_col}' not found in dataframe.")
        
        returns = np.log(df[price_col] / df[price_col].shift(1))

        output = df.copy()
        output["log_return"] = returns

        return output.dropna()
    
    def compute_simple_returns(self, df: pd.DataFrame, price_col: str = "Close") -> pd.DataFrame:
        """
        Compute simple returns for a given price column in the dataframe.
        """

        if price_col not in df.columns:
            raise ValueError(f"Price column '{price_col}' not found in dataframe.")
        
        returns = df[price_col].pct_change()

        output = df.copy()
        output["simple_return"] = returns

        return output.dropna()
    
    def rolling_volatility(self, df: pd.DataFrame, return_col: str = "log_return", window: int = 20) -> pd.DataFrame:
        """
        Compute rolling volatility (standard deviation) of returns over a specified window.
        """

        if return_col not in df.columns:
            raise ValueError(f"Return column '{return_col}' not found in dataframe.")
        
        return df[return_col].rolling(window=window).std()
