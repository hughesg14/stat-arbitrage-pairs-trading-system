import numpy as np
import pandas as pd

class PairRanker:

    def score(self, row):

        corr = row["correlation"]
        pval = row["pvalue"]
        hl = row["half_life"]
        beta = row["beta"]

        if np.isinf(hl) or np.isnan(hl):
            return -np.inf
        
        score = (
            2.0 * corr
            - 3.0 * pval
            - 0.01 * hl
            - 0.1 * abs(beta - 1)
        )

        return score
    
    def rank(self, df):

        df = df.copy()

        df["score"] = df.apply(self.score, axis=1)

        return df.sort_values("score", ascending=False)
    