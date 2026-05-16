from data.loader import MarketDataLoader
from src.models.spread import SpreadModel

loader = MarketDataLoader()
model = SpreadModel()

spy = loader.load_equity("SPY", "2020-01-01", "2024-01-01")
qqq = loader.load_equity("QQQ", "2020-01-01", "2024-01-01")

beta = model.fit_hedge_ratio(spy["Close"], qqq["Close"])
spread = model.calculate_spread(spy["Close"], qqq["Close"])
zscore = model.calculate_zscore(spread)

print(f"Hedge Ratio (Beta): {beta}")
print(zscore.tail())