from data.loader import MarketDataLoader
from src.pairs.screening_pipeline import PairScreeningPipeline
from src.pairs.ranking import PairRanker

loader = MarketDataLoader()

symbols = ["AAPL", "MSFT", "NVDA", "AMD"]

data = {
    s: loader.load_equity(s, "2020-01-01", "2024-01-01")
    for s in symbols
}

pipeline = PairScreeningPipeline()

results = pipeline.run(data)

print(results.iloc[0])
print(type(results.iloc[0]["correlation"]))

ranker = PairRanker()

ranked = ranker.rank(results)

print(ranked[["pair", "score", "correlation", "pvalue", "half_life"]])

