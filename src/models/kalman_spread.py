"""
Kalman filter hedge ratio estimation for pairs trading.

Replaces rolling OLS approach in RollingSpreadModel with a
state-space model where hedge ratio evolves as a random walk.

Model Details
-------------
    Observation : y_t = H_t @ theta_t + eps_t      eps_t ~ N(0, R)
    Transition  : theta_t = theta_{t-1} + w_t      w_t ~ N(0, Q)

    theta_t = [beta_t, alpha_t] - hedge ratio and intercept as joint state
    H_t = [x_t, 1] - observation matrix at time t
    R - scalar observation noise variance
    Q = delta/(1-delta) * I - process noise covariance

Parameters
----------
delta : float
    Controls speed of drift of beta.
    Default 1e-4 is a good start for daily equity pairs.

R : float | None
    Obs noise variance.
    If None, estimated from initial OLS fit on init_window bars.

init_window : int
    # of bars used to initialise state via OLS before Kalman recursion.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression



class KalmanSpreadModel:

    def __init__(
            self,
            delta: float = 1e-4,
            R: float = None,
            init_window: int = 60
    ):
        self.delta = delta
        self.R = R
        self.init_window = init_window

    
    # Core
    def _run_filter(
            self,
            x: np.ndarray,
            y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run Kalman filter

        Parameters
        ----------
        x, y: 1-D numpy arrays of equal length

        Returns
        -------
        betas      : (n,) array - filtered hedge ratio
        intercepts : (n,) array - filtered intercept
        variances  : (n,) array - posterior variance of beta
        """
        n = len(x)

        Q = (self.delta / (1.0 - self.delta)) * np.eye(2)

        if self.R is None:
            R = self._estimate_R(x, y)
        else:
            R = float(self.R)

        w = self.init_window
        ols = LinearRegression(fit_intercept=True)
        ols.fit(x[:w].reshape(-1, 1), y[:w])

        theta = np.array([ols.coef_[0], ols.intercept_])

        P = np.eye(2) * 1.0

        betas = np.full(n, np.nan)
        intercepts = np.full(n, np.nan)
        variances = np.full(n, np.nan)

        # Kalman recursion
        for t in range(n):
            H = np.array([[x[t], 1.0]])

            theta_pred = theta
            P_pred = P + Q

            S = H @ P_pred @ H.T + R

            K = P_pred @ H.T / S[0, 0]

            innov = y[t] - (H @ theta_pred)[0]

            theta = theta_pred + K.flatten() * innov

            # Joseph form
            I_KH = np.eye(2) - K @ H
            P = I_KH @ P_pred @ I_KH.T + R * K @ K.T

            betas[t] = theta[0]
            intercepts[t] = theta[1]
            variances[t] = P[0, 0]
        
        return betas, intercepts, variances
    
    def _estimate_R(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        Estimate R from residuals of initial OLS.
        """
        w = self.init_window
        ols = LinearRegression(fit_intercept=True)
        ols.fit(x[:w].reshape(-1, 1), y[:w])
        residuals = y[:w] - ols.predict(x[:w].reshape(-1, 1))
        return float(np.var(residuals))
    

    def compute_spread(
            self,
            x: pd.Series,
            y: pd.Series
    ) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        """
        Compute Kalman-filtered spread.

        Parameters
        ----------
        x : pd.Series - indep. variable (leg 1 price)
        y : pd.Series - dep. variable (leg 2 price)

        Returns
        -------
        spread    : pd.Series - (y - beta_t * x - alpha_t)
        beta      : pd.Series - hedge ratio
        intercept : pd.Series - intercept
        variance  : pd.Series - posterior var. of beta
        """
        x, y = x.align(y, join="inner")

        x_arr = x.values.astype(float)
        y_arr = y.values.astype(float)

        betas, intercepts, variances = self._run_filter(x_arr, y_arr)

        idx = x.index

        beta_s = pd.Series(betas, index=idx, name="beta")
        intercept_s = pd.Series(intercepts, index=idx, name="intercept")
        variance_s = pd.Series(variances, index=idx, name="beta_variance")

        spread = y - beta_s * x - intercept_s
        spread.name = "spread"

        return spread, beta_s, intercept_s, variance_s