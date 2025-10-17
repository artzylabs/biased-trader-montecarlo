import numpy as np
from src.agents import BiasedPolicy, pnl_biased, pnl_buy_hold, SymmetricPolicy, pnl_symmetric

def test_buy_hold_pnl():
    path = np.array([100, 110, 120])
    assert pnl_buy_hold(path) == 20

def test_biased_stops_out_on_loss():
    path = np.array([100, 98, 95, 94])  # crosses -5% at 95
    pnl = pnl_biased(path, BiasedPolicy(stop_loss=-0.05, trail_trigger=0.15, trail_gap=0.1))
    assert pnl == 95 - 100

def test_biased_trailing_after_trigger():
    # rises past +15%, then pulls back >10% from running max -> exit
    path = np.array([100, 118, 130, 125, 116])  # trigger at 115, running max 130, trail at 117
    pnl = pnl_biased(path, BiasedPolicy())
    assert pnl == 116 - 100

def test_symmetric_hits_take():
    path = np.array([100, 111, 112])
    pnl = pnl_symmetric(path, SymmetricPolicy(stop=-0.1, take=0.1))
    assert pnl == 10
