from data.loader import MarketDataLoader
from src.models.spread import SpreadModel
from src.pairs.screener import PairScreener

loader = MarketDataLoader()

aapl = loader.load_equity(
    "AAPL",
    "2020-01-01",
    "2024-01-01"   
)

msft = loader.load_equity(
    "MSFT",
    "2020-01-01",
    "2024-01-01"
)

data = aapl[["Close"]].join(
    msft[["Close"]],
    how="inner",
    lsuffix="_aapl",
    rsuffix="_msft"
).dropna()

x = data["Close_aapl"]
y = data["Close_msft"]

model = SpreadModel()

beta = model.fit_hedge_ratio(y, x)

spread = model.calculate_spread(y, x)

screener = PairScreener()

corr = screener.correlation(x, y)

coint_result = screener.cointegration_test(x, y)

half_life = screener.half_life(spread)

print(f"Correlation: {corr}")

print(f"Cointegration: {coint_result}")

print(f"Half-life: {half_life}")

print(f"Hedge Ratio (Beta): {beta}")