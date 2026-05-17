import pandas as pd
from itertools import combinations

from src.pairs.screener import PairScreener
from src.models.spread import SpreadModel

class PairScreeningPipeline:

    def __init__(self):
        self.screener = PairScreener()
        self.model = SpreadModel()

    def evaluate_pair(self, x, y) -> dict:

        beta = self.model.fit_hedge_ratio(y, x)
        spread = self.model.calculate_spread(y, x)

        corr = self.screener.correlation(x, y)
        coint = self.screener.cointegration_test(x, y)
        hl = self.screener.half_life(spread)

        return {
            "correlation": corr,
            "pvalue": coint["pvalue"],
            "half_life": hl,
            "beta": beta
        }
    
    def run(self, data_dict):

        results = []

        for a, b in combinations(data_dict.keys(), 2):

            x = data_dict[a]["Close"]
            y = data_dict[b]["Close"]

            metrics = self.evaluate_pair(x, y)

            results.append({
                "pair": f"{a}-{b}",
                "correlation": float(metrics["correlation"]),
                "pvalue": float(metrics["pvalue"]),
                "half_life": float(metrics["half_life"]),
                "beta": float(metrics["beta"])
            })

        return pd.DataFrame(results)