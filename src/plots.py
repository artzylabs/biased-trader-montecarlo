import numpy as np
import matplotlib.pyplot as plt
from typing import Dict

def _common_xlim(pnls: Dict[str, np.ndarray], clip=(1, 99)):
    """Choose a shared x-range using pooled percentiles to avoid tail domination."""
    arr = np.concatenate([np.asarray(v, float) for v in pnls.values()])
    lo = np.percentile(arr, clip[0])
    hi = np.percentile(arr, clip[1])
    # tiny padding
    pad = 0.05 * (hi - lo)
    return (lo - pad, hi + pad)

def plot_histograms(pnls: Dict[str, np.ndarray], bins: int = 100) -> None:
    """Legacy overlay; now with percentile clipping."""
    xlo, xhi = _common_xlim(pnls, clip=(1, 99))
    plt.figure()
    for name, arr in pnls.items():
        plt.hist(np.asarray(arr, float), bins=bins, alpha=0.4, density=True, label=name)
    plt.xlim(xlo, xhi)
    plt.xlabel("PnL (per 1 unit)")
    plt.ylabel("Density")
    plt.title("PnL Distributions (Overlay, clipped 1–99%)")
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_small_multiples(pnls: Dict[str, np.ndarray], bins: int = 80) -> None:
    """One histogram per strategy, shared x-axis for fair comparison."""
    names = list(pnls.keys())
    k = len(names)
    xlo, xhi = _common_xlim(pnls, clip=(1, 99))
    fig, axes = plt.subplots(k, 1, figsize=(7, 1.8*k), sharex=True)
    if k == 1:
        axes = [axes]
    for ax, name in zip(axes, names):
        arr = np.asarray(pnls[name], float)
        ax.hist(arr, bins=bins, density=True, alpha=0.7)
        ax.set_ylabel("Density")
        ax.set_title(name)
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("PnL (per 1 unit)")
    axes[-1].set_xlim(xlo, xhi)
    fig.suptitle("PnL Distributions (Small Multiples, clipped 1–99%)", y=0.98)
    fig.tight_layout()
    plt.show()

def plot_ecdf(pnls: Dict[str, np.ndarray]) -> None:
    """Empirical CDFs: for any x, what fraction of outcomes ≤ x? Great for p-quantiles."""
    plt.figure()
    for name, arr in pnls.items():
        x = np.sort(np.asarray(arr, float))
        y = np.linspace(0, 1, len(x), endpoint=False)
        plt.step(x, y, where="post", label=name)
    plt.xlabel("PnL (per 1 unit)")
    plt.ylabel("ECDF")
    plt.title("PnL ECDFs (full range)")
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_tail_symlog(pnls: Dict[str, np.ndarray], bins: int = 200) -> None:
    """Histogram overlay with symmetric log x-scale: shows center + tails together."""
    plt.figure()
    for name, arr in pnls.items():
        plt.hist(np.asarray(arr, float), bins=bins, density=True, alpha=0.35, label=name)
    plt.xscale("symlog")  # symmetric log handles negatives
    plt.xlabel("PnL (symlog scale)")
    plt.ylabel("Density")
    plt.title("PnL Distributions (Tail view, symlog x-scale)")
    plt.legend()
    plt.tight_layout()
    plt.show()
