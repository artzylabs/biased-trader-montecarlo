import numpy as np
from typing import Callable

def run_monte_carlo(prices: np.ndarray, pnl_fn: Callable[[np.ndarray], float]) -> np.ndarray:
    
    if prices.ndim != 2:
        raise ValueError("prices must be 2D: (n_paths, T)")
    n_paths = prices.shape[0]
    if n_paths == 0:
        return np.array([], dtype=float)
    
    pnl = np.array([pnl_fn(prices[i, :]) for i in range(n_paths)], dtype=float)


    return pnl
