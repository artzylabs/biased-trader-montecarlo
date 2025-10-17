from dataclasses import dataclass
import numpy as np

@dataclass
class MarketParams:
    mu: float = 0.08          # annual drift
    sigma: float = 0.25       # annual vol
    days: int = 252
    s0: float = 100.0
    seed: int | None = 42

def simulate_gbm(n_paths: int, params: MarketParams) -> np.ndarray:
    """
    Geometric Brownian Motion via log-return accumulation.
    Returns prices with shape (n_paths, days+1), column 0 = s0.
    """
    mu, sigma, days, s0, seed = (
        params.mu, params.sigma, params.days, params.s0, params.seed
    )
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()

    dt = 1.0 / days
    # Z ~ N(0,1) with shape (n_paths, days)
    Z = rng.standard_normal(size=(n_paths, days))
    # log-return increments
    dr = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    # cumulative log-returns; prepend zeros for t=0
    logS = np.cumsum(dr, axis=1)
    S_no0 = s0 * np.exp(logS)                # shape (n_paths, days)
    S0col = np.full((n_paths, 1), s0)        # day 0 column
    S = np.hstack([S0col, S_no0])            # shape (n_paths, days+1)

    return S