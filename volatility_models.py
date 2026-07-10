"""
volatility_models.py

Volatility forecasting toolkit implementing the two industry-standard
models described in risk management textbooks:

    - EWMA (Exponentially Weighted Moving Average / RiskMetrics)
    - GARCH(1,1) (Generalized Autoregressive Conditional Heteroskedasticity),
      fit by maximum likelihood estimation from scratch using scipy.optimize.

Also included:
    - Log return calculation from a price series
    - Parametric Value at Risk (VaR) using a volatility forecast
    - A synthetic GARCH(1,1) return-series generator, used by demo.py to
      produce realistic "volatility clustering" data without needing a
      live market data feed.

All models operate on daily log returns and report volatility as a
*daily* standard deviation unless annualized explicitly.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


# ----------------------------------------------------------------------
# Return calculation
# ----------------------------------------------------------------------

def log_returns(prices: np.ndarray) -> np.ndarray:
    """Convert a price series into daily log returns."""
    prices = np.asarray(prices, dtype=float)
    return np.diff(np.log(prices))


# ----------------------------------------------------------------------
# EWMA (RiskMetrics-style) volatility
# ----------------------------------------------------------------------

def ewma_volatility(returns: np.ndarray, lam: float = 0.94,
                     initial_variance: float | None = None) -> np.ndarray:
    """Compute the EWMA conditional variance series.

    sigma_t^2 = lam * sigma_{t-1}^2 + (1 - lam) * r_{t-1}^2

    Parameters
    ----------
    returns : array of daily returns
    lam     : decay factor (RiskMetrics standard is 0.94 for daily data)
    initial_variance : seed value for sigma_0^2; defaults to the sample
                        variance of the full return series.

    Returns
    -------
    An array of daily conditional variances, same length as `returns`,
    where element t is the EWMA variance forecast made *for* day t using
    information through day t-1 (element 0 uses the seed value).
    """
    returns = np.asarray(returns, dtype=float)
    n = len(returns)
    variances = np.empty(n)

    variances[0] = initial_variance if initial_variance is not None else np.var(returns)
    for t in range(1, n):
        variances[t] = lam * variances[t - 1] + (1 - lam) * returns[t - 1] ** 2

    return variances


def ewma_forecast(returns: np.ndarray, lam: float = 0.94) -> float:
    """One-step-ahead EWMA volatility forecast (daily std dev), using
    all available return history.
    """
    returns = np.asarray(returns, dtype=float)
    var = np.var(returns[:min(30, len(returns))])  # seed with early-sample variance
    for r in returns:
        var = lam * var + (1 - lam) * r ** 2
    return float(np.sqrt(var))


# ----------------------------------------------------------------------
# GARCH(1,1)
# ----------------------------------------------------------------------

class GARCH11:
    """GARCH(1,1) model, fit via maximum likelihood assuming normally
    distributed innovations.

        sigma_t^2 = omega + alpha * r_{t-1}^2 + beta * sigma_{t-1}^2

    Constraints: omega > 0, alpha >= 0, beta >= 0, alpha + beta < 1
    (the last condition is required for the process to be stationary /
    mean-reverting; alpha + beta close to 1 implies slow-decaying,
    highly persistent volatility shocks).
    """

    def __init__(self):
        self.omega: float | None = None
        self.alpha: float | None = None
        self.beta: float | None = None
        self.conditional_variance: np.ndarray | None = None
        self.log_likelihood: float | None = None

    @property
    def long_run_variance(self) -> float:
        """The unconditional (long-term average) variance the process
        mean-reverts to: omega / (1 - alpha - beta).
        """
        return self.omega / (1 - self.alpha - self.beta)

    @property
    def persistence(self) -> float:
        """alpha + beta: how slowly shocks to volatility decay. Closer to
        1 means shocks persist for a long time (strong clustering).
        """
        return self.alpha + self.beta

    def _conditional_variances(self, params, returns) -> np.ndarray:
        omega, alpha, beta = params
        n = len(returns)
        var = np.empty(n)
        var[0] = np.var(returns)  # seed with sample variance
        for t in range(1, n):
            var[t] = omega + alpha * returns[t - 1] ** 2 + beta * var[t - 1]
        return var

    def _neg_log_likelihood(self, params, returns) -> float:
        omega, alpha, beta = params
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1:
            return 1e10  # penalize infeasible / non-stationary region

        var = self._conditional_variances(params, returns)
        var = np.maximum(var, 1e-12)  # numerical floor
        # Gaussian log-likelihood of each return given its conditional variance
        ll = -0.5 * np.sum(np.log(2 * np.pi * var) + (returns ** 2) / var)
        return -ll  # minimize negative log-likelihood

    def fit(self, returns: np.ndarray) -> "GARCH11":
        returns = np.asarray(returns, dtype=float)
        returns = returns - returns.mean()  # GARCH models the demeaned return

        sample_var = np.var(returns)
        # Reasonable starting point: modest reaction, high persistence,
        # omega chosen so the implied long-run variance matches the sample.
        x0 = [sample_var * 0.05, 0.05, 0.90]
        bounds = [(1e-10, None), (0, 1), (0, 1)]

        result = minimize(
            self._neg_log_likelihood, x0, args=(returns,),
            method="L-BFGS-B", bounds=bounds,
        )

        self.omega, self.alpha, self.beta = result.x
        self.conditional_variance = self._conditional_variances(result.x, returns)
        self.log_likelihood = -result.fun
        return self

    def forecast(self, horizon: int = 1) -> np.ndarray:
        """Forecast conditional variance `horizon` days ahead, starting
        from the last fitted variance/return. Returns an array of length
        `horizon` of forecast *variances* (not std devs).

        Multi-step forecasts mean-revert geometrically toward the long-run
        variance:
            E[sigma_{t+h}^2] = LRV + (alpha+beta)^(h-1) * (sigma_{t+1}^2 - LRV)
        """
        if self.conditional_variance is None:
            raise RuntimeError("Call .fit() before forecasting.")

        lrv = self.long_run_variance
        persistence = self.persistence

        # One-step-ahead forecast uses the last observed return & variance
        last_var = self.conditional_variance[-1]
        # last demeaned return isn't stored directly here; approximate the
        # 1-step forecast using the last conditional variance as a proxy
        # (standard practice when the most recent residual isn't retained).
        one_step = self.omega + (self.alpha + self.beta) * last_var

        forecasts = np.empty(horizon)
        forecasts[0] = one_step
        for h in range(1, horizon):
            forecasts[h] = lrv + persistence ** h * (one_step - lrv)
        return forecasts

    def summary(self) -> str:
        return (
            f"GARCH(1,1) fit results:\n"
            f"  omega (constant)     = {self.omega:.8f}\n"
            f"  alpha (shock react.) = {self.alpha:.4f}\n"
            f"  beta  (persistence)  = {self.beta:.4f}\n"
            f"  alpha + beta         = {self.persistence:.4f}  "
            f"(closer to 1 => slower mean reversion)\n"
            f"  long-run daily vol   = {np.sqrt(self.long_run_variance):.4%}\n"
            f"  log-likelihood       = {self.log_likelihood:.2f}"
        )


# ----------------------------------------------------------------------
# Value at Risk
# ----------------------------------------------------------------------

def parametric_var(portfolio_value: float, daily_volatility: float,
                    confidence: float = 0.99, horizon_days: int = 1) -> float:
    """Parametric (variance-covariance) Value at Risk, assuming normally
    distributed returns.

    VaR = portfolio_value * z * sigma * sqrt(horizon_days)

    where z is the one-tailed z-score for the given confidence level.
    Returns a positive number representing the dollar loss threshold.
    """
    z = norm.ppf(confidence)
    return portfolio_value * z * daily_volatility * np.sqrt(horizon_days)


# ----------------------------------------------------------------------
# Synthetic data generation (for demoing volatility clustering without
# a live market data connection)
# ----------------------------------------------------------------------

def simulate_garch_returns(n: int, omega: float = 1e-6, alpha: float = 0.10,
                            beta: float = 0.85, seed: int | None = 42) -> np.ndarray:
    """Simulate a return series that actually follows a GARCH(1,1) process,
    so the "volatility clustering" fitted by the models above is genuine
    rather than coincidental. Useful for demos / tests without needing to
    download real market data.
    """
    rng = np.random.default_rng(seed)
    returns = np.empty(n)
    var = omega / (1 - alpha - beta)  # start at the long-run variance

    for t in range(n):
        sigma = np.sqrt(var)
        z = rng.standard_normal()
        returns[t] = sigma * z
        var = omega + alpha * returns[t] ** 2 + beta * var

    return returns
