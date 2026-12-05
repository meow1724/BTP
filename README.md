# Incremental Maximum Weighted Bipartite Matching under Edge-Weight Uncertainty

Maintains a **provably optimal** maximum-weight matching in a bipartite graph while
edges arrive one at a time and edge weights are only known as intervals. Exact
weights can be revealed by costly *queries*; the goal is to query as little as
possible and to update faster than recomputing from scratch.

> Status: research code accompanying a manuscript in preparation.

## Problem
- Edges arrive one by one. Each has a known weight or an open interval `(L, U)`.
- A query reveals one exact weight at unit cost.
- After every insertion the output matching must be a maximum-weight matching
  **for every weight assignment consistent with what is known** (a *verified* matching).
- Minimise (1) total queries, measured against an offline optimum, and (2) update time.

Example settings: task or ride assignment, ad allocation, record linkage, where
match scores are expensive to verify and the graph keeps changing.

## Results (all measured, see `results/`)
| Experiment | Result |
|---|---|
| Correctness | 0 failures vs an independent SciPy oracle on 4,000+ insertions, 23 graph types |
| Query bound | Never exceeded 2ν·OPT; tight on the lower-bound gadget (2k queries vs OPT = 1, k ≤ 64) |
| Queries vs exact OPT | mean 1.7× OPT on 400 small instances (brute-force OPT) |
| Shortest-path runs | exactly 4 per insertion that needs no query |
| Speed vs SciPy rebuild | 11.8× (sparse, 6K vertices), 3.8× (sparse, 2K), 2.6× (grid), 2.8–3.3× (digits similarity graph) |

![summary](graph_types_summary.png)

## Limitations (honest)
- On stars, hubs, small graphs and dense graphs, a compiled from-scratch solver (SciPy) is
  faster than this Python implementation (0.14×–1.0×).
- Query savings depend on interval tightness. On real feature data with wide intervals,
  82–96% of uncertain edges still had to be queried, though still close to the OPT lower bound.
- Synthetic weights for structural families; real data limited to scikit-learn / NetworkX datasets.
  MovieLens-style loader provided but not yet benchmarked at scale.

## Quick start
```bash
pip install numpy scipy matplotlib networkx scikit-learn
```
```python
from inc_umwm import IncUMWM
alg = IncUMWM(nA=3, nB=3)
# insert(a, b, lo, hi, true_weight): lo=hi=None means the exact weight is already known.
# true_weight simulates the hidden value a query would reveal.
alg.insert(0, 0, 10, 20, 15)
alg.insert(1, 1, None, None, 7)
alg.insert(0, 1, 5, 25, 12)
print(alg.matching_edges(), "queries:", alg.queries)
```

## Reproduce
```bash
python3 run_experiments.py      # correctness, exact-OPT ratio, tight gadget, scaling (~2.5 min)
python3 run_families.py         # sparse / dense / hub / star / grid / community graphs
python3 run_real.py             # scikit-learn + NetworkX real data
python3 run_real_graph.py u.data --delim tab --cols 0 1 2 3 --max-edges 20000   # your own dataset
```

## Layout
| File | Purpose |
|---|---|
| `inc_umwm.py` | algorithm, independent checkers, brute-force OPT, baselines |
| `families.py` | graph generators, real-data builders, benchmark runner |
| `run_*.py` | experiment drivers |
| `results/` | raw JSON/JSONL results and plots |

## Method (high level)
Maintains a lexicographically optimal matching with a dual certificate, repairs it
with shortest-path computations when an edge arrives, and queries only when no matching
can yet be verified.

## Citation
Preprint in preparation. Author: Tarandeep Kaur.