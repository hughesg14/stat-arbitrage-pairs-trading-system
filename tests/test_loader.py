from data.loader import MarketDataLoader

loader = MarketDataLoader()

df_single_ticker = loader.load_equity("SPY", "2020-01-01", "2021-01-01")

df_multiple_tickers = loader.load_multiple(["SPY", "AAPL"], "2020-01-01", "2021-01-01")


print(df_single_ticker.head())
print(df_single_ticker.isna().sum())
print(df_single_ticker.index.is_monotonic_increasing)

print(df_multiple_tickers.head())
print(df_multiple_tickers.isna().sum())
print(df_multiple_tickers.index.is_monotonic_increasing)