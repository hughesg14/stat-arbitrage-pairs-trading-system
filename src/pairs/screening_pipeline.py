import pandas as pd
from itertools import combinations
from typing import Optional

from src.pairs.screener import PairScreener
from src.models.spread import SpreadModel

class PairScreeningPipeline:
    """
    Screens all pairs in a universe and returns a ranked, filtered DataFrame.

    Default thresholds (all configurable):
        - pvalue       < 0.05   : cointegration significant at 5%
        - half_life    in [2, 252]: mean-reverts within a trading year, but no so fast to be noise
        - correlation  > 0.5    : pairs must share meaningful co-movement
    """

    def __init__(
        self,
        pvalue_threshold: float = 0.10,
        min_half_life: float = 2.0,
        max_half_life: float = 252.0,
        min_correlation: float = 0.5,
    ):
        self.screener = PairScreener()
        self.model = SpreadModel()
        self.pvalue_threshold = pvalue_threshold
        self.min_half_life = min_half_life
        self.max_half_life = max_half_life
        self.min_correlation = min_correlation

    def _generate_pairs(
        self,
        data_dict: dict,
        sector_map: Optional[dict],
    ) -> list[tuple[str, str]]:
        """
        Generate candidate pairs.

        Parameters
        ----------
        data_dict : tickers available in the data
        sector_map : optional dict mapping sector name -> list of tickers.
                        If provided, only within-sector pairs are generated.
                        Tickers not present in data_dict are silently skipped.

        Returns
        -------
        list of (ticker_a, ticker_b) tuples
        """
        available = set(data_dict.keys())
 
        if sector_map is None:
            return list(combinations(sorted(available), 2))
 
        pairs = []
        for sector, tickers in sector_map.items():
            in_data = [t for t in tickers if t in available]
 
            if len(in_data) < 2:
                print(f"  [INFO] Sector '{sector}': "
                      f"only {len(in_data)} symbol(s) in data, skipping")
                continue
 
            pairs.extend(combinations(in_data, 2))
 
        # Deduplicate preserving order (handles tickers in multiple sectors)
        return list(dict.fromkeys(pairs))
    


    def evaluate_pair(self, x: pd.Series, y: pd.Series) -> dict:
        beta, intercept = self.model.fit_hedge_ratio(y, x)
        spread = self.model.calculate_spread(y, x)
 
        corr = self.screener.correlation(x, y)
        coint = self.screener.cointegration_test(x, y)
        hl = self.screener.half_life(spread)
 
        return {
            "correlation": corr,
            "pvalue":      coint["pvalue"],
            "half_life":   hl,
            "beta":        beta,
            "intercept":   intercept,
        }

    def _passes_filter(self, row: dict) -> bool:
        hl = row["half_life"]
        return (
            row["pvalue"] < self.pvalue_threshold
            and self.min_half_life <= hl <= self.max_half_life
            and row["correlation"] > self.min_correlation
        )
    
    def run(
        self,
        data_dict: dict,
        sector_map: Optional[dict] = None,
    ) -> pd.DataFrame:
        """
        Parameters
        ----------
        data_dict : dict mapping ticker -> DataFrame (must have a 'Close' column)
        sector_map : optional dict from landscape.SECTOR_MAP.
                        When provided, restricts screening to within-sector pairs.

        Returns
        -------
        pd.DataFrame - filtered pair metrics, ready for the ranking function
        Columns: pair, correlation, pvalue, half_life, beta, intercept, passed_filter
        """
        pairs = self._generate_pairs(data_dict, sector_map)
 
        mode = "within-sector only" if sector_map else "all pairs (no sector constraint)"
        print(f"  Generating {len(pairs)} candidate pairs ({mode})")
 
        results = []

        for a, b in pairs:
            x = data_dict[a]["Close"]
            y = data_dict[b]["Close"]
 
            try:
                metrics = self.evaluate_pair(x, y)
            except Exception as e:
                print(f"  [WARN] Skipping {a}-{b}: {e}")
                continue
 
            row = {
                "pair":        f"{a}-{b}",
                "correlation": float(metrics["correlation"]),
                "pvalue":      float(metrics["pvalue"]),
                "half_life":   float(metrics["half_life"]),
                "beta":        float(metrics["beta"]),
                "intercept":   float(metrics["intercept"]),
            }
            row["passed_filter"] = self._passes_filter(row)
            results.append(row)
 
        df = pd.DataFrame(results)
 
        if df.empty:
            print("  No pairs evaluated. Check sector_map and data_dict keys match.")
            return df
 
        filtered = (
            df[df["passed_filter"]]
            .drop(columns="passed_filter")
            .reset_index(drop=True)
        )
 
        print(f"  Screened {len(df)} pairs → {len(filtered)} passed filters "
              f"(pvalue<{self.pvalue_threshold}, "
              f"hl∈[{self.min_half_life},{self.max_half_life}], "
              f"corr>{self.min_correlation})")
 
        return filtered