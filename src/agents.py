import numpy as np
from dataclasses import dataclass

@dataclass
class BiasedPolicy:
    stop_loss: float = -0.05        # -5% from entry
    trail_trigger: float = 0.15     # activate trailing stop once +15% over entry
    trail_gap: float = 0.10         # trailing distance 10% from running max

def pnl_biased(price_path: np.ndarray, policy: BiasedPolicy) -> float:
    """
    Heuristic: cut losers early; hold winners long with trailing stop after trigger.
    Models loss aversion (quick loss cut) + hope bias (let winners run).
    Returns PnL for 1 share.
    """
    entry = float(price_path[0])
    stop_px = entry * (1 + policy.stop_loss)

    activated = False
    running_max = entry
    trail_level = None

    for p in price_path[1:]:
        p = float(p)

        # --- Cut losers early ---
        if p <= stop_px:
            return p - entry

        # --- Activate trailing stop once threshold surpassed ---
        if not activated and p >= entry * (1 + policy.trail_trigger):
            activated = True
            running_max = p
            trail_level = running_max * (1 - policy.trail_gap)

        # --- Manage trailing stop ---
        if activated:
            if p > running_max:
                running_max = p
                trail_level = running_max * (1 - policy.trail_gap)
            if p <= trail_level:
                return p - entry

    # --- If never exited, close at horizon ---
    return float(price_path[-1]) - entry

def pnl_buy_hold(price_path: np.ndarray) -> float:
    """ Buy at t=0, sell at horizon. """
    return float(price_path[-1]) - float(price_path[0])


@dataclass
class SymmetricPolicy:
    stop: float = -0.10
    take: float = 0.10

def pnl_symmetric(price_path: np.ndarray, policy: SymmetricPolicy) -> float:
    """
    Exit when price moves +/- thresholds from entry, else close at horizon.
    Represents a 'rational' symmetric stop/take rule.
    """
    entry = float(price_path[0])
    up = entry * (1 + policy.take)
    down = entry * (1 + policy.stop)

    for p in price_path[1:]:
        p = float(p)
        if p >= up:           # TAKE should fire immediately
            return up - entry
        if p <= down:         # STOP should fire immediately
            return down - entry

    return float(price_path[-1]) - entry