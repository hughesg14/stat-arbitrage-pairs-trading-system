from data.loader import MarketDataLoader
from src.pairs.screening_pipeline import PairScreeningPipeline
from src.pairs.ranking import PairRanker
from src.backtest.multi_pair_portfolio import MultiPairBacktest
from src.models.rolling_spread import RollingSpreadModel

loader = MarketDataLoader()

symbols = ["AAPL", "MSFT", "NVDA", "AMD"]

data = {
    s: loader.load_equity(s, "2020-01-01", "2024-01-01")
    for s in symbols
}

pipeline = PairScreeningPipeline()

results = pipeline.run(data)

ranker = PairRanker()

ranked = ranker.rank(results)

top_pairs = ranked.head(3)["pair"]

spreads = {}

for pair in top_pairs:

    a, b = pair.split("-")

    x = data[a]["Close"]

    y = data[b]["Close"]

    rolling_model = RollingSpreadModel(window=60)

    spread, beta_series = rolling_model.compute_spread(x, y)

    spread = (spread - spread.mean()) / spread.std()
    spreads[pair] = spread.diff().dropna()

bt = MultiPairBacktest(cost=0.0005)

portfolio_pnl = bt.run_portfolio(spreads)

print(portfolio_pnl.cumsum().tail())

print(portfolio_pnl.diff().describe())
print(portfolio_pnl.diff().mean())
print(portfolio_pnl.diff().std())



