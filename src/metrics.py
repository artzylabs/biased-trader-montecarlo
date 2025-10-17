import numpy as np
import pandas as pd

def summarize_pnl(pnl: np.ndarray) -> pd.Series:
    """
    Return summary stats for a PnL vector.
    Keys: mean, median, stdev, skew, p5, p25, p75, p95, win_rate, max_loss, max_gain
    """
    pnl = np.asarray(pnl, dtype=float)
    s = pd.Series(pnl)
    return pd.Series({
        "mean": s.mean(),
        "median": s.median(),
        "stdev": s.std(ddof=1),
        "skew": s.skew(),
        "p5": np.percentile(pnl, 5),
        "p25": np.percentile(pnl, 25),
        "p75": np.percentile(pnl, 75),
        "p95": np.percentile(pnl, 95),
        "win_rate": float((pnl > 0).mean()),
        "max_loss": pnl.min(),
        "max_gain": pnl.max()
    })

def compare(pnls: dict[str, np.ndarray]) -> pd.DataFrame:
    """
    Build a table of summary stats per strategy.
    Row = metric, columns = strategy names.
    """
    cols = {}
    for name, arr in pnls.items():
        cols[name] = summarize_pnl(arr)
    return pd.DataFrame(cols)
