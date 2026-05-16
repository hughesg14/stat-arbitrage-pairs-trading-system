from datetime import datetime
import yfinance as yf
import pandas as pd


class MarketDataLoader:

    def __init__(self, adjust_prices: bool = True):
        self.adjust_prices = adjust_prices

    def load_equity(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        """
        Load the data for a single ticker
        """

        df = yf.download(
            tickers=ticker,
            start=start,
            end=end,
            auto_adjust=self.adjust_prices,
            progress=False
        )

        df = self._clean(df)
        df.columns = df.columns.get_level_values(0)
        df["ticker"] = ticker

        return df

    def load_multiple(self, tickers: list[str], start: str, end: str) -> pd.DataFrame:
        """
        Load data for multiple tickers into a single dataframe
        """

        frames = []

        for t in tickers:
            df = self.load_equity(t, start, end)
            frames.append(df)

        combined_df = pd.concat(frames)

        combined_df = combined_df.sort_index()

        return combined_df

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Internal cleaning of data.

        Enforces the following:
        - datetime index
        - sorted index
        - no duplicate timestamps
        - drop missing rows
        """

        if df.empty:
            return df
        
        df.index = pd.to_datetime(df.index)

        df = df.sort_index()

        df = df[~df.index.duplicated(keep="first")]

        df = df.dropna()

        return df
