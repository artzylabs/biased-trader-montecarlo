# Biased Trader Monte Carlo

A Python simulation that models how cognitive biases shape trading behavior.  
Inspired by Daniel Kahneman’s *Thinking, Fast and Slow* (Parts 2–4: Heuristics, Overconfidence, and Prospect Theory).

---

## Overview

This project simulates traders using different decision rules in a stochastic market:

- **Buy & Hold** - rational benchmark that holds through all noise.  
- **Symmetric ±10%** - rule-based strategy with equal stop-loss and take-profit.  
- **Biased** - heuristic rule: *cut losers early, hold winners long* (loss aversion and hope bias).

Each strategy trades in identical simulated markets generated via **Geometric Brownian Motion** and is compared across thousands of Monte Carlo runs.

---

## Features

- Geometric Brownian Motion market simulation  
- Multiple trading heuristics and rational benchmarks  
- Monte Carlo comparison of PnL distributions  
- Summary statistics: mean, stdev, skew, percentiles, win rate  
- Visualization tools: histograms, ECDFs, and tail analysis  
- Reproducible unit tests for all core modules  

---

## Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/<your-username>/biased-trader-montecarlo.git
cd biased-trader-montecarlo
pip install -r requirements.txt

Usage
Run the baseline simulation:

bash
Copy code
python -m examples.run_baseline
You’ll see:

A summary table comparing each trader’s performance

Visualized PnL distributions and tails

Example snippet:

python
Copy code
from src.market import MarketParams
from src.agents import BiasedPolicy

mp = MarketParams(mu=0.08, sigma=0.25, days=252, s0=100, seed=None)
policy = BiasedPolicy(stop_loss=-0.03, trail_trigger=0.10, trail_gap=0.05)
Change parameters to explore how loss aversion, risk tolerance, or market volatility affect results.

Example Output
Metric	Biased	Buy&Hold	Sym±10%
Mean	~2.1	~8.7	~1.3
Skew	~3.0	~0.8	−0.2
Win rate	0.32	0.58	0.56

File Structure
graphql
Copy code
biased-trader-montecarlo/
├─ src/                    # Core modules
│  ├─ market.py            # GBM market generator
│  ├─ agents.py            # Trader rules (biased, symmetric, hold)
│  ├─ simulate.py          # Monte Carlo runner
│  ├─ metrics.py           # Summary statistics
│  └─ plots.py             # Visualization tools
├─ examples/
│  └─ run_baseline.py      # Example simulation runner
├─ tests/                  # Unit tests for reproducibility
│  ├─ test_market.py       # Tests for GBM generator
│  ├─ test_agents.py       # Tests for trading rules
│  └─ test_metrics.py      # Tests for metric calculations
├─ requirements.txt
├─ .gitignore
└─ README.md

Conceptual Background
The simulation connects behavioral finance to computational modeling:

Heuristics & Biases → fast, intuitive decision rules.

Overconfidence → belief in the rule’s reliability despite randomness.

Prospect Theory → asymmetry between pain of losses and pleasure of gains.

This framework visualizes how bias parameters reshape PnL distributions - a practical demonstration of System 1 vs. System 2 behavior in markets.

License
MIT License © 2025 Eyal Artzy