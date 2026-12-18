# CausalTensor

CausalTensor is a Python package for causal inference and policy evaluation on panel data. Given an outcome matrix **O** (N units x T time periods) and a treatment mask **Z**, it estimates the average treatment effect on the treated (ATT) using seven modern estimators.

[![Tests](https://github.com/TianyiPeng/causaltensor/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/TianyiPeng/causaltensor/actions/workflows/tests.yml)
[![PyPI Version](https://img.shields.io/pypi/v/causaltensor)](https://pypi.org/project/causaltensor/)
[![Documentation Status](https://readthedocs.org/projects/causaltensor/badge/?version=latest)](https://causaltensor.readthedocs.io/en/latest/)
[![PyPI Downloads](https://static.pepy.tech/badge/causaltensor)](https://pepy.tech/projects/causaltensor)
[![Coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/TianyiPeng/causaltensor/coverage-badge/coverage.json)](https://github.com/TianyiPeng/causaltensor/actions/workflows/tests.yml)

---

## Installation

```bash
pip install causaltensor
```

The package installs its solver and dataset dependencies automatically.

---

## Quick start

```python
from causaltensor.datasets import PanelDataset
from causaltensor.cauest import DIDPanelSolver

ds = PanelDataset.from_builtin("smoking")  # California Prop 99 panel
O, Z = ds.O, ds.Z

result = DIDPanelSolver(O, Z).fit()
print(f"ATT estimate: {result.tau:.3f}")
print(f"Counterfactual shape: {result.baseline.shape}")
```

---

## Workflows

| Workflow | Purpose | Key API |
| --- | --- | --- |
| Real panel estimation | Estimate treatment effects from observed panel data. | `PanelDataset`, `*PanelSolver.fit()` |
| Synthetic data generation | Generate panels with known treatment effects for simulations. | `causaltensor.synthetic.generate` |
| Semi-synthetic benchmarking | Evaluate estimators by injecting treatment effects into real data. | `causaltensor.semi_synthetic.run_experiment` |

---

## Seven estimators

All seven estimators share the same two-step API. Construct with `(O, Z)` and call `.fit()`. Covariates can be supplied through `X`. Available inference depends on the estimator and design, with standard errors, confidence intervals or p-values where supported.


| Estimator                 | Class                      | `estimate()` key         | Treatment patterns | Reference                                                                |
| ------------------------- | -------------------------- | ------------------------ | ------------------ | ------------------------------------------------------------------------ |
| Difference-in-Differences | `DIDPanelSolver`           | `OLS_DID`                | Block, Staggered   | [Chamberlain 1982](http://web.mit.edu/insong/www/pdf/FEmatch-twoway.pdf) |
| Synthetic Diff-in-Diffs   | `SDIDPanelSolver`          | `SDID`                   | Block, Staggered   | [Arkhangelsky et al. 2021](https://arxiv.org/pdf/1812.09970.pdf)         |
| De-biased Convex PR       | `DCPanelSolver`            | `DCPR`                   | All                | [Farias, Li & Peng 2021](https://arxiv.org/abs/2106.02780)               |
| Matrix Completion NNM     | `MCNNMPanelSolver`         | `MC_NNM_CV`              | All                | [Athey et al. 2021](https://arxiv.org/abs/1710.10251)                    |
| Covariance PCA            | `CovariancePCAPanelSolver` | `CovPCA`                 | All                | [Xiong & Pelger 2019](https://arxiv.org/abs/1910.08273)                  |
| OLS Synthetic Control     | `OLSSCPanelSolver`         | `SC`                     | Block, Staggered   | [Abadie & Gardeazabal 2003](http://www.jstor.org/stable/3132164)         |
| Robust Synthetic Control  | `RSCPanelSolver`           | `RSC`                    | Block, Staggered   | [Amjad et al. 2018](https://arxiv.org/abs/1811.07426)                    |


---

## Tutorials

Four notebooks cover the main workflows and result inspection.

### Real panel estimation

Apply estimators to observed panels, starting with the bundled California Prop 99 dataset. Covers data loading, fitting, and interactive counterfactual plots.

[Open in GitHub](https://github.com/TianyiPeng/causaltensor/blob/main/tutorials/01_real_observed_panels.ipynb)
[Open In Colab](https://colab.research.google.com/github/TianyiPeng/causaltensor/blob/main/tutorials/01_real_observed_panels.ipynb)

### Synthetic data generation

Explore estimation accuracy under full experimental control: convergence as N/T grow, sensitivity to rank misspecification, and noise sensitivity.

[Open in GitHub](https://github.com/TianyiPeng/causaltensor/blob/main/tutorials/02_synthetic_dgp.ipynb)
[Open In Colab](https://colab.research.google.com/github/TianyiPeng/causaltensor/blob/main/tutorials/02_synthetic_dgp.ipynb)

### Semi-synthetic benchmarking

Inject synthetic treatment effects into the Basque dataset and benchmark all seven methods across four treatment patterns (IID, Block, Staggered, Adaptive).

[Open in GitHub](https://github.com/TianyiPeng/causaltensor/blob/main/tutorials/03_semi_synthetic_benchmarks.ipynb)
[Open In Colab](https://colab.research.google.com/github/TianyiPeng/causaltensor/blob/main/tutorials/03_semi_synthetic_benchmarks.ipynb)

### Interpreting results

Understand what `solver.fit()` returns: how to read the ATT estimate, fitted counterfactual (`baseline`), fit diagnostics (`untreated_r2`, `control_rmse`, `pre_exposure_rmse`, `rmspe_ratio`), the `summary()` table, and `plot_actual_vs_counterfactual()`. Also covers estimator-specific internals (SDID donor/time weights, MC-NNM low-rank component, SC donor weights, DC-PR sandwich SE, CovPCA factor matrix).

[Open in GitHub](https://github.com/TianyiPeng/causaltensor/blob/main/tutorials/04_inspecting_results.ipynb)
[Open In Colab](https://colab.research.google.com/github/TianyiPeng/causaltensor/blob/main/tutorials/04_inspecting_results.ipynb)

---

## Datasets

```python
from causaltensor.datasets import PanelDataset, available_datasets

print(available_datasets())
ds = PanelDataset.from_builtin("basque")  # .O, .Z, .unit_index, .time_index
```

### Bundled datasets

Bundled data include `smoking`, `basque`, and the PWT panels. Other registered datasets require local files supplied through `datasets_path`. See `PanelDataset` in the [API docs](https://causaltensor.readthedocs.io/).

### External datasets

External datasets used in the TMLR study include

- `dunnhumby` — [dunnhumby Source Files](https://www.dunnhumby.com/source-files/)
- `movielens` — [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/)
- `jsa_dc` — [Job Search Assistance demonstration, Upjohn Institute](https://www.upjohn.org/data-tools/employment-research-data-center/assisting-unemployment-insurance-claimants-long-term-impact-job-search-assistance-demonstration)

---

## Documentation

Full API reference, tutorial overviews, and installation notes at **[causaltensor.readthedocs.io](https://causaltensor.readthedocs.io/)**.

---

## Related empirical study

CausalTensor was used to compare causal effect estimators in [CausalTensor: A Reproducible Empirical Benchmark for Causal Effect Estimation with Panel Data](https://openreview.net/forum?id=L3Ujg4tzu4) (Jain and Peng, TMLR, 2026).
