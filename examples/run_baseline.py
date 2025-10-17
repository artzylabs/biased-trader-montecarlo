from src.market import MarketParams, simulate_gbm
from src.agents import BiasedPolicy, pnl_biased, pnl_buy_hold, SymmetricPolicy, pnl_symmetric
from src.simulate import run_monte_carlo
from src.metrics import compare
from src.plots import plot_histograms
import numpy as np
from src.plots import plot_histograms, plot_small_multiples, plot_ecdf, plot_tail_symlog

if __name__ == "__main__":
    mp = MarketParams(mu=0.08, sigma=0.25, days=252, s0=100, seed=42)
    S = simulate_gbm(n_paths=20000, params=mp)

    biased = run_monte_carlo(S, lambda path: pnl_biased(path, BiasedPolicy()))
    buyhold = run_monte_carlo(S, pnl_buy_hold)
    sym = run_monte_carlo(S, lambda path: pnl_symmetric(path, SymmetricPolicy()))

    table = compare({"Biased": biased, "Buy&Hold": buyhold, "Sym±10%": sym})
    print(table.round(3))

    pnls = {"Biased": biased, "Buy&Hold": buyhold, "Sym±10%": sym}

    
    plot_histograms(pnls, bins=120)

    
    plot_small_multiples(pnls, bins=100)

    
    plot_ecdf(pnls)

    
    plot_tail_symlog(pnls, bins=240)


