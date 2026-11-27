# Ranking Beats 1 − 1/e on General Graphs

Code and solver logs accompanying *Ranking Beats 1 − 1/e on General Graphs* by Mahsa Derakhshan and Tao Yu.

**Paper:** [Ranking Beats 1 − 1/e on General Graphs (PDF)](https://github.com/sigact-stoc/stoc2027/releases/download/papers-1/683.pdf).

The repository implements the discretized linear program used to analyze Ranking on general graphs and on graphs with restricted odd girth. The general-graph computation at `n = 21` supports the paper's 0.635 approximation guarantee. The mathematical formulation and its connection to the approximation ratio are given in the manuscript.

## Repository contents

| Path | Contents |
|---|---|
| [`STOC2027.py`](STOC2027.py) | Model construction |
| [`Table_4_results/`](Table_4_results/) | General-graph experiments at different discretization levels |
| [`Table_5_results/`](Table_5_results/) | Experiments with different odd-girths |
| [`Table_6_results/`](Table_6_results/) | Experiments with `odd_girth = 999999999` |

## Code organization

The script follows Sections 5–10 of the manuscript: coarse and detailed profile probabilities, flow networks, monotonicity constraints, symmetry constraints, and odd-girth constraints. Comments identify the corresponding definitions and constraints. Flow-related odd-girth constraints are integrated into the flow-network section.

The flow representation uses binary interval trees and canonical box covers to share intermediate nodes. Canonical covers are cached and source expressions with identical supports are grouped.

## Running the code

The script requires Python, `gurobipy`, `psutil`, and a Gurobi license that supports the model size. The archived `n = 21` experiment used Gurobi 13.0.3.

```bash
python -m pip install gurobipy psutil
python STOC2027.py
```

Parameters are set near the top of `STOC2027.py`.

| Parameter | Current default | Meaning |
|---|---:|---|
| `n` | `5` | Discretization levels |
| `odd_girth` | `3` | Odd-girth lower bound; use an odd integer at least 3 |
| `Threads` | `32` | Gurobi thread limit; adjust to the available hardware |

For a small initial run, set `n = 1` and `odd_girth = 3`. To use the general-graph configuration associated with the 0.635 result, set `n = 21` and `odd_girth = 3`. Larger discretizations require substantially more memory and computation.

## Numerical results and reproduction

| Configuration | Reported dual objective | Solver log |
|---|---:|---|
| `n = 5`, `odd_girth = 3` | 0.614302684 | [n05_og3.log](Table_4_results/n05_og3.log) |
| `n = 21`, `odd_girth = 3` | 0.635230048 | [n21_og3.log](Table_4_results/n21_og3.log) |

The final barrier iteration in the `n = 21` log reports a dual objective of approximately 0.635230048. The script's final `Objective` line reports `model.ObjVal`; the primal and dual objectives can be inspected separately in the barrier log.

The archived `n = 21` model has 9,660,955 variables, 6,711,849 constraints, and 88,392,175 nonzero coefficients. The run used 64 solver threads on an Intel Xeon Platinum 8375C system and took approximately 67 hours of solver time. The log records the solver version, parameters, model statistics, and convergence history.

For comparisons with the archived experiments, consult the settings in the corresponding log. The current script defaults to 32 threads and omits some benchmark summary lines present in the archived output. Runtime and final numerical digits may differ with the solver version and settings.
