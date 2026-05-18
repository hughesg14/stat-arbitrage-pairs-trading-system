"""
A 2-state Hidden Markov Model for spread regime detection.

Each bar is either:
    State 0 - Mean-rverting : spread oscillates around zero -> trade
    State 1 - Trending : spread drifts persistently -> stay flat

Architecture
------------
Walk-forward fitting:
    - Fit HMM on all data upto bar t
    - Decode probabilities for next 'refit_every' bars
    - Causal

State identification
--------------------
    - After refit, label states by return variance
    - Handles HMM label-switching between refits
"""

import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from hmmlearn import hmm



class RegimeDetector:

    def __init__(
            self,
            init_window: int = 120,
            refit_every: int = 60,
            regime_threshold: float = 0.5,
            n_iter: int = 200,
            random_state: int = 42,
            train_window: int = 252,
            vr_window: int = 60,
            vr_lag: int = 5
    ):
        """
        Parameters
        ----------
        init_window      : minimum bars needed before first fit
        refit_every      : bars between refits
        regime_threshold : P(mean-reverting) threshold for signal gating
        n_iter           : EM iterations fro HMM fitting
        random_state     : reproducibility seed
        train_window : rolling windw of bars used to train HMM.
        vr_window : rolling window for variance ratio estimation
        vr_lag : lag k for variance ratio (VR(k))
        """
        self.init_window = init_window
        self.train_window = train_window
        self.refit_every = refit_every
        self.vr_window = vr_window
        self.vr_lag = vr_lag
        self.regime_threshold = regime_threshold
        self.n_iter = n_iter
        self.random_state = random_state
 
        self._model = None
        self._mr_state = 0

    

    def _build_features(self, spread: pd.Series) -> np.ndarray:
        """
        Make 3-feature matrix for HMM.

        col 0 - spread returns
        col 1 - variance ratio
        col 2 - rolling return std
        """
        k = self.vr_lag
        w = self.vr_window
        min_p = max(k + 1, w // 4)
 
        returns = spread.diff().fillna(0)
        returns_k = spread.diff(k).fillna(0)
 
        feat_ret = returns.values

        var1 = returns.rolling(w, min_periods=min_p).var().replace(0, np.nan)
        vark = returns_k.rolling(w, min_periods=min_p).var().replace(0, np.nan)
        vr = (vark / (k * var1)).fillna(1.0).clip(0.0, 3.0)
        feat_vr = vr.values
 
        feat_std = (
            returns.rolling(w, min_periods=min_p)
            .std()
            .fillna(returns.std())
            .values
        )
 
        return np.column_stack([feat_ret, feat_vr, feat_std])


    def _fit(self, spread: pd.Series) -> None:
        """
        Fit 2-state Gaussian HMM on spread window.
        Identifies and stores mean-reverting state.
        """
        features = self._build_features(spread)
 
        model = hmm.GaussianHMM(
            n_components=2,
            covariance_type="diag",
            n_iter=self.n_iter,
            random_state=self.random_state
        )
        try:
            model.fit(features)
        except Exception:
            return
 
        self._model = model
 
        return_vars = [
            float(np.asarray(model.covars_[i]).ravel()[0])
            for i in range(2)
        ]
        self._mr_state = int(np.argmin(return_vars))

    

    def walk_forward(self, spread: pd.Series) -> pd.Series:
        """
        Estimate P(mean-reverting state) via walk-forward.

        Parameters
        ----------
        spread: pd.Series

        Returns
        -------
        pd.Series - P(mean-reverting) at each bar. NaN for first init_window bars.
                    Vals in [0, 1].
        """
        n = len(spread)
        proba = np.full(n, np.nan)
 
        for start in range(self.init_window, n, self.refit_every):
 
            # Rolling training window
            train_start = max(0, start - self.train_window)
            self._fit(spread.iloc[train_start:start])
 
            if self._model is None:
                continue
 
            end = min(start + self.refit_every, n)
            features = self._build_features(spread.iloc[start:end])
 
            try:
                state_probs      = self._model.predict_proba(features)
                proba[start:end] = state_probs[:, self._mr_state]
            except Exception:
                proba[start:end] = 0.0
 
        return pd.Series(proba, index=spread.index, name="mr_proba")



    def regime_mask(self, spread: pd.Series) -> pd.Series:
        """
        Returns binary Series: 1 = trade, 0 = stay flat.
        """
        proba = self.walk_forward(spread)
        mask = (proba >= self.regime_threshold).astype(int)
        mask[proba.isna()] = 0
        return mask.rename("regime_mask")