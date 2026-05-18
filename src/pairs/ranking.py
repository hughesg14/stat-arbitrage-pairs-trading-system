import numpy as np
import pandas as pd

from src.utils.stats import zscore_normalize




class PairRanker:
    """
    Ranks pair candidates by a composite score built from z-score normalized
    components, so no single metric dominates due to scale.

    Score components and direction:
        + correlation : higher is better (stronger co-movement)
        - pvalue      : lower is better (stronger cointegration evidence)
        - half_life   : lower is better (faster mean reversion)
        - |beta - 1|  : lower is better (closer to dollar-neutral hedge)

    Weights are configurable. Defaults reflect practitioner preference
    for cointegration strength > reversion speed > hedge neutrality.
    """

    DEFAULT_WEIGHTS = {
        "correlation": 1.0,
        "pvalue": 1.5,
        "half_life": 1.0,
        "beta_penalty": 0.5
    }

    def __init__(self, weights: dict = None):
        self.weights = weights or self.DEFAULT_WEIGHTS

    def _build_components(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute and normalize each scoring component.
        Normalization is cross-sectional - scores are comparable across universes.
        """
        c = pd.DataFrame(index=df.index)

        # Higher corr -> better -> normalize and keep sign
        c["corr_z"] = zscore_normalize(df["correlation"])

        # Lower pval -> better -> negate after normalizing
        c["pval_z"] = -zscore_normalize(df["pvalue"])

        # Lower hl -> better -> negate after normalizing
        hl_clipped = df["half_life"].clip(upper=252)
        c["hl_z"] = -zscore_normalize(hl_clipped)

        # Closer to beta->1 -> better -> negate abs deviation
        c["beta_z"] = -zscore_normalize(df["beta"].sub(1).abs())

        return c

    def score(self, df: pd.DataFrame) -> pd.Series:
        """
        Compute composite score for a DataFrame of candidate pairs.
        Requires columns: correlations, pvalue, half_life, beta.
        """
        if len(df) < 2:
            return pd.Series(0.0, index=df.index)

        w = self.weights
        c = self._build_components(df)

        return (
            w["correlation"] * c["corr_z"]
            + w["pvalue"] * c["pval_z"]
            + w["half_life"] * c["hl_z"]
            + w["beta_penalty"] * c["beta_z"]
        )

    
    def rank(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Rank candidate pairs by composite score, descending.

        Parameters
        ----------
        df : pd.DataFrame - output of PairScreeningPipeline.run()


        Returns
        -------
        pd.DataFrame - same rows, sorted by score descending with appended 'score' column
        """
        df = df.copy()
        df["score"] = self.score(df)
        return df.sort_values("score", ascending=False).reset_index(drop=True)
    