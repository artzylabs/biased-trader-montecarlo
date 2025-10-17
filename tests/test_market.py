import numpy as np
from src.market import MarketParams, simulate_gbm

def test_gbm_shape():
    S = simulate_gbm(123, MarketParams(days=10, s0=100))
    assert S.shape == (123, 11)
    assert np.allclose(S[:,0], 100)

def test_gbm_monotonic_if_sigma_zero():
    S = simulate_gbm(100, MarketParams(mu=0.1, sigma=0.0, days=5, s0=100))
    # deterministic exponential growth
    assert np.all(np.diff(S, axis=1) > 0)
