Estimators
==========

CausalTensor provides seven estimators for panel treatment effects. Choose a
method based on the treatment pattern, available donors and plausible structure
of untreated outcomes. No method is uniformly best across settings.

Choosing a method
-----------------

.. list-table::
   :header-rows: 1
   :widths: 15 40 23 22

   * - Method
     - Model and assumptions
     - Benchmark patterns
     - Inference
   * - OLS_DID
     - Two-way fixed effects with parallel trends.
     - Block, staggered
     - Unit-clustered SE
   * - SDID
     - Weights donor units and pretreatment periods before fitting DID.
     - Block, staggered
     - Optional unit bootstrap
   * - SC
     - Fits a convex combination of never-treated donors to pretreatment history.
     - Block, staggered
     - Optional unit placebo p-values
   * - RSC
     - Denoises the donor panel using a low-rank approximation.
     - Block, staggered
     - Optional unit placebo p-values
   * - MC_NNM_CV
     - Imputes untreated outcomes using nuclear-norm regularization.
     - IID, block, staggered, adaptive
     - Optional unit bootstrap
   * - CovPCA
     - Estimates latent factors from untreated entries using covariance-adjusted PCA.
     - IID, block, staggered, adaptive
     - Optional unit bootstrap
   * - DCPR
     - Jointly models a low-rank baseline and treatment effects, then debiases.
     - IID, block, staggered, adaptive
     - Sandwich SE without covariates

These are the default benchmark combinations. Identification also depends on
the assignment mechanism and the available untreated observations. DID can be
hard to interpret with heterogeneous effects under staggered adoption.

Treatment patterns
~~~~~~~~~~~~~~~~~~

* **Block** treats a subset of units from a common start time onward.
* **Staggered** allows units to adopt at different times and remain treated.
* **IID** assigns treatment independently across eligible unit-time cells.
* **Adaptive** assigns treatment based on the baseline trajectory. The
  benchmark generator can trigger a fixed-duration intervention at a local
  low over a lookback window.

IID and adaptive masks can include intermittent exposure.

Common interface
----------------

``O`` is an outcome matrix and ``Z`` is a binary treatment mask, both shaped
``(N, T)`` for N units and T periods. A value of 1 in ``Z`` marks a treated
cell. Optional covariates ``X`` generally have shape ``(N, T, K)``; SC uses
unit-level predictors of shape ``(N, K)``. Use exogenous covariates and avoid
conditioning on variables affected by treatment.

The examples below share this panel. Each method section can be run after
this setup.

.. code-block:: python

   import numpy as np
   from causaltensor.cauest import DIDPanelSolver

   rng = np.random.default_rng(42)
   O = rng.normal(size=(24, 3)) @ rng.normal(size=(3, 30))
   O += rng.normal(scale=0.3, size=O.shape)
   Z = np.zeros_like(O)
   Z[:4, 18:] = 1
   O += 0.5 * Z
   X = rng.normal(size=(*O.shape, 1))
   O += 0.8 * X[:, :, 0]

Each solver's ``fit()`` returns a result object.

.. code-block:: python

   result = DIDPanelSolver(O, Z, X=X).fit()
   result.summary()
   print(result.tau, result.baseline.shape)

Example summary output

.. code-block:: text

   ========================================================
     DIDResult
   ========================================================
     Panel                     : 24 units x 30 periods
     Treated cells             : 48 / 720  (6.7%)
     Treated units             : 4
     Treatment pattern         : Block  (T0 = 18)
   --------------------------------------------------------
     ATT (tau)                 : 0.497505
     Std dev (tau)             : 0.130219
     95% normal CI             : [0.242281, 0.75273]
     Normal p-value (tau=0)    : 0.000133166
     Inference method          : unit-clustered CR0

     --- Fit diagnostics ---
     Untreated R2              : 0.3372
     Control RMSE              : 1.2008
     Pre-exp. RMSE (pooled)    : 1.21334  (672 cells)
     Pre-exp. RMSE (treated)   : 1.31317  (72 cells)
     RMSPE ratio               : 0.3789

     --- Model internals ---
     covariate_coefs         : [0.819111]
     row_FE (unit)           : min=-0.3325  mean=-0.01624  max=0.3756
     col_FE (time)           : min=-0.2541  mean=1.203e-17  max=0.4301
   ========================================================

Inspect the fitted counterfactual and diagnostics through ``result.baseline``,
``result.residuals``, ``result.effect_matrix``, ``result.untreated_r2`` and
``result.pre_exposure_rmse``. A good pretreatment fit is useful evidence about
fit and does not establish a causal effect.

The shared plotting method returns a Plotly figure for a unit. Treatment
periods are highlighted.

.. code-block:: python

   fig = result.plot_actual_vs_counterfactual(unit=0)
   fig.show()

For full summaries and visualizations across all seven estimators, see
:doc:`tutorials/04_inspecting_results`.

Estimator details
-----------------

DID
~~~

DID fits additive unit and time effects with a treatment coefficient. Parallel
trends and the interpretation of a common coefficient matter, especially
when effects vary across cohorts or time. The result exposes
``row_fixed_effects``, ``column_fixed_effects`` and covariate coefficients
``beta``. A unit-clustered SE is available.

.. code-block:: python

   result = DIDPanelSolver(O, Z, X=X).fit()
   result.summary()
   print(result.beta, result.std_tau)

Related reference
   Bertrand, M., Duflo, E., and Mullainathan, S. (2004).
   `How Much Should We Trust Differences-in-Differences Estimates?
   <https://doi.org/10.1162/003355304772839588>_`
   *Quarterly Journal of Economics*, 119(1), 249–275.
   Discusses inference with serially correlated outcomes.

SDID
~~~~

SDID balances donor units and pretreatment periods before estimating a
weighted DID effect. It needs never-treated donors and supports common or
staggered adoption. Inspect ``unit_weights`` and ``time_weights`` for a
common onset. For staggered adoption, inspect ``cohort_effects``,
``cohort_weights``, ``cohort_unit_weights`` and ``cohort_time_weights``.

.. code-block:: python

   from causaltensor.cauest import SDIDPanelSolver

   result = SDIDPanelSolver(O, Z).fit(bootstrap=100, random_state=0)
   result.summary()
   print(result.unit_weights, result.time_weights)

Related reference
   Arkhangelsky, D., Athey, S., Hirshberg, D. A., Imbens, G. W., and Wager, S.
   (2021).
   `Synthetic Difference-in-Differences
   <https://doi.org/10.1257/aer.20190159>_`.
   *American Economic Review*, 111(12), 4088–4118.

SC
~~

SC fits a convex combination of never-treated donors to each treated unit's
pretreatment history. Inspect the donor weights in ``beta``, donor indices
in ``control_units``, and per-unit effects in ``individual_te``. Optional
unit-level predictors enter through ``X``; their relative importance is
reported in ``V``.

.. code-block:: python

   predictors = rng.normal(size=(len(O), 2))
   from causaltensor.cauest import OLSSCPanelSolver

   result = OLSSCPanelSolver(O, Z, X=predictors, pval=True).fit()
   result.summary()
   print(result.individual_te, result.V)

Related reference
   Abadie, A., Diamond, A., and Hainmueller, J. (2010).
   `Synthetic Control Methods for Comparative Case Studies: Estimating the
   Effect of California's Tobacco Control Program
   <https://doi.org/10.1198/jasa.2009.ap08746>_`.
   *Journal of the American Statistical Association*, 105(490), 493–505.

RSC
~~~

RSC denoises the never-treated donor panel with a low-rank approximation and
fits treated units using their pretreatment observations. The default
``suggest_r=-1`` selects rank automatically; provide a positive rank to
examine sensitivity. Optional placebo tests return unit-level p-values in
``individual_te``.

.. code-block:: python

   from causaltensor.cauest import RSCPanelSolver

   result = RSCPanelSolver(O, Z, suggest_r=2).fit(pval=True)
   result.summary()
   print(result.individual_te)

Related reference
   Amjad, M., Shah, D., and Shen, D. (2018).
   `Robust Synthetic Control <https://jmlr.org/beta/papers/v19/17-777.html>_`.
   *Journal of Machine Learning Research*, 19(22), 1–51.

MC-NNM
~~~~~~

MC-NNM estimates the untreated panel with nuclear-norm regularization.
Sufficient observed untreated cells and low-rank structure are important.
The default ``fit()`` uses cross-validation to select regularization. ``M`` is
the low-rank component and ``baseline`` includes the fitted fixed effects
and covariate adjustment.

.. code-block:: python

   from causaltensor.cauest import MCNNMPanelSolver

   result = MCNNMPanelSolver(O, Z, X=X).fit(bootstrap=20, random_state=0)
   result.summary()
   print(result.M.shape, result.beta)

Related reference
   Athey, S., Bayati, M., Doudchenko, N., Imbens, G., and Khosravi, K. (2021).
   `Matrix Completion Methods for Causal Panel Data Models
   <https://doi.org/10.1080/01621459.2021.1891924>_`.
   *Journal of the American Statistical Association*, 116(536), 1716–1730.

CovPCA
~~~~~~

CovPCA estimates latent factors using untreated observations. Inspect the
unit factor matrix ``U`` and the fitted counterfactual. Rank can be fixed
with ``suggest_r`` or selected automatically. Use the solver directly
to choose cross-validation instead of the default spectral selection.

.. code-block:: python

   from causaltensor.cauest import CovariancePCAPanelSolver

   result = CovariancePCAPanelSolver(
       O, Z, X=X, rank_selection="cv"
   ).fit(bootstrap=20, random_state=0)
   result.summary()
   print(result.U.shape)

Related reference
   Xiong, R., and Pelger, M. (2023).
   `Large Dimensional Latent Factor Modeling with Missing Observations and
   Applications to Causal Inference
   <https://www.sciencedirect.com/science/article/pii/S0304407622000914>_`.
   *Journal of Econometrics*, 233(1), 271–301.

DC-PR
~~~~~

DC-PR jointly estimates a low-rank baseline and treatment effects, then
applies a debiasing correction. Treatment variation must be distinguishable
from the baseline. Specify ``suggest_r`` or use automatic rank selection.
The result contains the counterfactual and, for unadjusted fits, a sandwich
standard error. Covariate-adjusted fits do not report an SE.

.. code-block:: python

   from causaltensor.cauest import DCPanelSolver

   result = DCPanelSolver(O, Z).fit(suggest_r=2)
   result.summary()
   print(result.tau, result.std_tau)

Related reference
   Farias, V., Li, A., and Peng, T. (2021).
   `Learning Treatment Effects in Panels with General Intervention Patterns
   <https://proceedings.neurips.cc/paper/2021/hash/7504adad8bb96320eb3afdd4df6e1f60-Abstract.html>_`.
   *Advances in Neural Information Processing Systems*, 34.

Auxiliary benchmarking baseline
-------------------------------

``TC_BASELINE`` compares treated outcomes with the mean of currently untreated
units in each period. The ATT averages these differences over treated cells.
It provides a simple comparison for benchmarking and does not adjust for
covariates or unit differences. Each treated period needs at least one
untreated unit.

.. code-block:: python

   from causaltensor.real import fit

   result = fit(O, Z, "TC_BASELINE")
   print(result.tau, result.baseline.shape)

Inference and limitations
-------------------------

``result.std_tau`` is available when the estimator reports an SE.
``result.normal_ci(level=0.95)`` and ``result.normal_pvalue(null=0)`` use
a normal approximation and return None when no SE is available. The
validity of these outputs depends on the estimator's assumptions. Unit-clustered
normal-approximation inference can be unreliable with very few treated units.

SDID, MC-NNM and CovPCA offer optional unit bootstraps. Draws refit the model
and may be expensive. SDID requires at least two donors and two treated units
per cohort; MC-NNM and CovPCA also need multiple treated units. The small
draw counts above illustrate the interface. Use more draws for inference.

SC and RSC placebo p-values compare treated units with donor placebos. Their
interpretation depends on donor comparability. They do not supply a general
ATT standard error. See :doc:`evaluation` for empirical A/A calibration.

Missing observations
--------------------

Some solvers accept an observation mask ``Omega`` at construction, where 1
marks an observed cell. Consult the solver reference for support and donor
requirements. The treatment mask ``Z`` does not mark missing outcomes.

