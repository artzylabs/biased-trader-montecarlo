import numpy as np
from src.metrics import summarize_pnl

def test_summary_contains_keys():
    pnl = np.array([-10, 0, 10])
    s = summarize_pnl(pnl)
    for k in ["mean","median","stdev","skew","p5","p95","win_rate","max_loss","max_gain"]:
        assert k in s.index
