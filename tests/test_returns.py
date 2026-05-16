from data.loader import MarketDataLoader
from src.features.returns import ReturnsCalculator

loader = MarketDataLoader()
engine = ReturnsCalculator()

df = loader.load_equity("SPY", "2020-01-01", "2021-01-01")

log_returns_df = engine.compute_log_returns(df)
simple_returns_df = engine.compute_simple_returns(df)
rolling_volatility = engine.rolling_volatility(log_returns_df)

print(log_returns_df.head())
print(simple_returns_df.head())
print(rolling_volatility.head(30))

df_multiple = loader.load_multiple(["SPY", "AAPL"], "2020-01-01", "2021-01-01")

log_returns_multiple = engine.compute_log_returns(df_multiple)
simple_returns_multiple = engine.compute_simple_returns(df_multiple)
rolling_volatility_multiple = engine.rolling_volatility(log_returns_multiple)

print(log_returns_multiple.head())
print(simple_returns_multiple.head())
print(rolling_volatility_multiple.head(30))