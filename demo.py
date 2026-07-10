"""
demo.py

End-to-end walkthrough of the volatility forecasting toolkit:

    1. Simulate a return series that genuinely exhibits volatility
       clustering (a real GARCH(1,1) data-generating process), so we
       have ground truth to sanity-check against.
    2. Fit EWMA and GARCH(1,1) models to the simulated returns.
    3. Compare their in-sample fitted volatility against each other and
       against a rolling realized volatility measure.
    4. Produce multi-day-ahead volatility forecasts from GARCH and show
       the mean-reversion toward the long-run average.
    5. Compute 1-day 99% parametric Value at Risk for a sample portfolio
       using each model's current volatility estimate.
    6. Save a chart (volatility_comparison.png) showing returns and the
       fitted/forecast volatility paths.

Run with:  python demo.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt

from volatility_models import (
    simulate_garch_returns,
    ewma_volatility,
    ewma_forecast,
    GARCH11,
    parametric_var,
)


def rolling_realized_vol(returns: np.ndarray, window: int = 20) -> np.ndarray:
    """Simple trailing rolling standard deviation, for visual comparison
    against the model-implied volatility paths. First `window-1` entries
    are NaN (not enough history yet).
    """
    n = len(returns)
    out = np.full(n, np.nan)
    for t in range(window, n + 1):
        out[t - 1] = np.std(returns[t - window:t])
    return out


def main() -> None:
    # --- 1. Simulate data with genuine volatility clustering -----------
    print("Simulating 1,000 days of returns from a true GARCH(1,1) process...")
    n_days = 1000
    true_omega, true_alpha, true_beta = 1e-6, 0.10, 0.85
    returns = simulate_garch_returns(n_days, true_omega, true_alpha, true_beta, seed=7)
    print(f"  True parameters:  omega={true_omega:.2e}, alpha={true_alpha}, beta={true_beta}")
    print(f"  Annualized realized vol over full sample: {np.std(returns) * np.sqrt(252):.2%}\n")

    # --- 2. Fit EWMA -----------------------------------------------------
    print("Fitting EWMA (lambda=0.94, RiskMetrics standard)...")
    ewma_var = ewma_volatility(returns, lam=0.94)
    ewma_vol = np.sqrt(ewma_var)
    current_ewma_vol = ewma_forecast(returns, lam=0.94)
    print(f"  Current EWMA daily vol forecast: {current_ewma_vol:.4%}")
    print(f"  Annualized: {current_ewma_vol * np.sqrt(252):.2%}\n")

    # --- 3. Fit GARCH(1,1) ------------------------------------------------
    print("Fitting GARCH(1,1) via maximum likelihood...")
    model = GARCH11().fit(returns)
    print(model.summary())
    garch_vol = np.sqrt(model.conditional_variance)
    print()

    # --- 4. Multi-step-ahead GARCH forecast -------------------------------
    horizon = 20
    forecast_var = model.forecast(horizon)
    forecast_vol = np.sqrt(forecast_var)
    print(f"GARCH {horizon}-day-ahead volatility forecast (mean-reverting toward long-run avg):")
    for h in (1, 5, 10, 20):
        print(f"  Day +{h:>2}: {forecast_vol[h-1]:.4%} daily "
              f"({forecast_vol[h-1] * np.sqrt(252):.2%} annualized)")
    print(f"  Long-run daily vol: {np.sqrt(model.long_run_variance):.4%}\n")

    # --- 5. Value at Risk --------------------------------------------------
    portfolio_value = 10_000_000  # $10M portfolio
    var_ewma = parametric_var(portfolio_value, current_ewma_vol, confidence=0.99)
    var_garch = parametric_var(portfolio_value, forecast_vol[0], confidence=0.99)
    print(f"1-day 99% VaR on a ${portfolio_value:,.0f} portfolio:")
    print(f"  Using EWMA volatility:  ${var_ewma:,.0f}")
    print(f"  Using GARCH volatility: ${var_garch:,.0f}\n")

    # --- 6. Plot -------------------------------------------------------
    realized = rolling_realized_vol(returns, window=20)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    axes[0].plot(returns, color="#4C72B0", linewidth=0.7)
    axes[0].set_title("Simulated Daily Returns (GARCH(1,1) data-generating process)")
    axes[0].set_ylabel("Log return")
    axes[0].axhline(0, color="black", linewidth=0.5)

    axes[1].plot(garch_vol, label="GARCH(1,1) fitted vol", color="#C44E52", linewidth=1.2)
    axes[1].plot(ewma_vol, label="EWMA fitted vol", color="#55A868", linewidth=1.2, alpha=0.8)
    axes[1].plot(realized, label="20-day rolling realized vol", color="#8172B2",
                 linewidth=1.0, linestyle="--", alpha=0.8)
    axes[1].axhline(np.sqrt(model.long_run_variance), color="gray", linestyle=":",
                     label="GARCH long-run vol")
    axes[1].set_title("Volatility Forecasts: GARCH vs EWMA vs Realized")
    axes[1].set_ylabel("Daily volatility (std dev)")
    axes[1].set_xlabel("Day")
    axes[1].legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    out_path = "volatility_comparison.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved chart to {out_path}")


if __name__ == "__main__":
    main()
