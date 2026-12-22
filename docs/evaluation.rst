Simulation and evaluation
=========================

Choose a workflow based on the source of the outcomes. Real observed panels
support estimation and fit diagnostics. Semi-synthetic experiments inject known
effects into historical panel structures for A/A, power and heterogeneous-effect
evaluation. Fully synthetic panels provide control over the data-generating
process for sensitivity, robustness and computational profiling.

Real observed
-------------

Load an observed panel and align its treatment mask with the outcome matrix.
For example, the smoking dataset contains a treatment assignment for California.
See :doc:`datasets` for data availability and preparation.

.. code-block:: python

   from causaltensor.datasets import load_dataset
   from causaltensor.utils.panel import prepare_panel
   from causaltensor.real import estimate, fit

   Y, Z_df, X = load_dataset("smoking")
   O, Z = prepare_panel(Y, Z_df)
   estimates = estimate(O, Z, ["OLS_DID", "SDID"], verbose=False)
   print(estimates)

   result = fit(O, Z, "OLS_DID")
   result.summary()
   print(result.baseline.shape)

Compare estimates and inspect the fitted counterfactual against observed
pre-treatment outcomes. The true treatment effect is generally unknown for
observed panels. Covariates can be passed as ``X`` to ``fit`` or ``estimate``
after aligning their rows with the units in ``O``.

Semi-synthetic
--------------

Use historical panel structure with injected effects to assess recovery and detection.

Experiments
~~~~~~~~~~~

Use an observed panel as a baseline and inject known effects under newly
drawn assignments. The observed mask identifies treated units in the source
panel. The default ``baseline_type="control"`` uses never-treated rows. Set
``baseline_type="pre-treatment"`` to use all units in periods before the
first observed treatment. This option requires an observed treatment start.
The output has one row per method, pattern, effect level and trial.

.. code-block:: python

   from causaltensor.datasets import PanelDataset
   from causaltensor.semi_synthetic import run_experiment

   panel = PanelDataset.from_builtin("smoking")
   O, Z = panel.O, panel.Z
   results = run_experiment(O, Z, methods=["OLS_DID", "SDID"],
                            patterns=["Block", "Staggered"],
                            treatment_levels=[0.1, 0.2], n_trials=3, seed=0,
                            verbose=False)
   print(results[["method", "pattern", "tau_star", "tau_hat", "error"]])

The relative error is ``abs(tau_hat - tau_star) / abs(tau_star)`` when the true effect is nonzero.
Inspect missing estimates and failed trials before aggregating errors.

The default method mapping restricts methods to supported benchmark patterns.
An explicit method list runs each listed method on the requested patterns;
choose compatible combinations.

A/A and empirical power
~~~~~~~~~~~~~~~~~~~~~~~

A/A draws estimate the null distribution. Power compares estimates under
injected alternatives with the method- and pattern-specific empirical
threshold for absolute ATT. Calibration depends on the assignment mechanism
and baseline used in the simulation.

.. code-block:: python

   from causaltensor.semi_synthetic import (
       run_aa_test, empirical_critical_abs_tau, run_empirical_power_grid,
   )

   null = run_aa_test(O, Z, methods=["OLS_DID"], patterns=["Block"],
                      n_trials=20, seed=1, verbose=False)
   thresholds = empirical_critical_abs_tau(null, alpha=0.05)
   _, power = run_empirical_power_grid(
       O, Z, null, [0.0, 0.1, 0.2], methods=["OLS_DID"], patterns=["Block"],
       n_trials_per_effect=20, seed=2,
   )
   print(thresholds, power)

The thresholds table contains ``critical_abs_tau`` and ``n_null`` for each
method and pattern. The power table reports the rejection fraction, the
number of usable trials and Wilson intervals ``ci_low`` and ``ci_high``.
Use independent seeds for null calibration and power trials. Use more trials
for stable tail quantiles and power estimates.

.. code-block:: python

   import plotly.express as px

   fig = px.line(power, x="relative_effect", y="power", color="method",
                 markers=True, range_y=[0, 1],
                 hover_data=["ci_low", "ci_high", "n_trials"])
   fig.show()

Heterogeneous effects
~~~~~~~~~~~~~~~~~~~~~

``run_cate`` injects unit-level effects based on standardized covariates and
returns a metrics table and group-average effects. Groups split each
covariate at its median. The current experiment uses block assignment. `root_pehe` measures unit-effect error and `corr` measures correlation
between estimated and true unit effects.

.. code-block:: python

   import numpy as np
   from causaltensor.semi_synthetic import run_cate

   rng = np.random.default_rng(2)
   X = rng.normal(size=(len(O), 2))
   metrics, gates = run_cate(O, Z, X, covariate_names=["a", "b"],
                             betas=[1, -1], methods=["OLS_DID"],
                             n_trials=3, verbose=False)
   print(metrics, gates)

Synthetic
---------

Data generation
~~~~~~~~~~~~~~~

Use ``generate`` to create panels with known treatment effects. It returns
``(O, Z, tau_true)``, where ``O`` is the observed outcome matrix, ``Z`` is the
treatment mask and ``tau_true`` is the injected average effect on treated
cells. With ``treatment_level=None``, no effect is injected and the true ATT
is zero even if ``Z`` contains treated cells.

Basic example
^^^^^^^^^^^^^

.. code-block:: python

   from causaltensor.synthetic import generate
   from causaltensor.cauest import DIDPanelSolver

   O, Z, tau_true = generate(
       N=40, T=30, rank=3, treatment_pattern="Block",
       treatment_level=0.2, seed=42,
   )
   result = DIDPanelSolver(O, Z).fit()
   print("True ATT:", tau_true, "Estimated ATT:", result.tau)

Panel dimensions and factors
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Parameter
     - Effect
   * - ``N``, ``T``
     - Number of units and time periods. Vary both to study short panels,
       long panels and scalability.
   * - ``rank``
     - Number of latent factors in the baseline. Use a rank no larger than
       the smaller panel dimension.
   * - ``M_type``
     - ``"normal"`` uses Gaussian factors. ``"nonneg"`` uses Gamma factors
       and produces a nonnegative baseline.
   * - ``mean_M``
     - Mean of the Gaussian factors or target mean of the nonnegative
       baseline. The nonnegative generator uses at least 1.
   * - ``scale_M``
     - Standard deviation of Gaussian factors. It does not control the
       Gamma factors.
   * - ``normalize_M``
     - Rescales the baseline to unit standard deviation before injecting
       effects and noise. It does not center the baseline.

Noise and dependence
^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - ``noise_type``
     - Behavior
   * - ``"normal"``
     - Independent Gaussian noise with standard deviation ``noise_scale``.
   * - ``"ar1"``
     - Gaussian noise correlated over time within each unit. Set ``rho``
       between -1 and 1 and use ``noise_scale`` for the marginal standard
       deviation.
   * - ``"student_t"``
     - Heavy-tailed noise scaled to the requested standard deviation.
       Set ``df`` above 2 for finite variance.
   * - ``"poisson"``
     - Count outcomes sampled from the nonnegative treated mean.
       Use ``M_type="nonneg"``. ``noise_scale`` is unused.

Treatment assignment
^^^^^^^^^^^^^^^^^^^^

* ``"Block"`` treats selected units from a common start onward.
* ``"Staggered"`` gives selected units different adoption times.
* ``"IID"`` independently assigns treatment across unit-time cells.
* ``"Adaptive"`` uses a noisy baseline trajectory and a lookback rule
  to trigger treatment episodes.
* ``None`` produces an all-zero mask.

The generator samples assignment parameters from the panel dimensions.
Use the same seed to reproduce a scenario.

Effect size and heterogeneity
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``treatment_level`` sets the target ATT relative to the mean absolute
baseline outcome. For example, 0.2 targets 20% of that magnitude.
``sigma_unit_scale`` and ``sigma_time_scale`` control unit and time variation
injected effects. Setting ``baseline_dependent=True`` instead makes effects
proportional to the absolute baseline and ignores these two scale options.
With ``treatment_level=None``, assignment can still be present for null experiments.

Example scenarios
^^^^^^^^^^^^^^^^^

These examples vary one or more settings to illustrate different panel
structures. Each call returns its own outcome, mask and true ATT.

.. code-block:: python

   from causaltensor.synthetic import generate

   short = generate(N=100, T=12, rank=2, seed=1)
   untreated = generate(N=50, T=30, treatment_pattern=None, seed=7)
   constant_effect = generate(
       N=50, T=30, noise_scale=0, treatment_pattern="Block",
       treatment_level=0.2, sigma_unit_scale=0, sigma_time_scale=0, seed=8,
   )
   long = generate(N=30, T=100, rank=5, noise_type="ar1", rho=0.8,
                   treatment_pattern="Staggered", treatment_level=0.1, seed=2)
   heavy_tails = generate(N=80, T=40, rank=4, noise_type="student_t",
                          df=3, noise_scale=2, treatment_pattern="IID",
                          treatment_level=0.2, seed=3)
   counts = generate(N=60, T=50, rank=3, M_type="nonneg", mean_M=10,
                     noise_type="poisson", treatment_pattern="Adaptive",
                     treatment_level=0.1, seed=4)
   heterogeneous = generate(N=50, T=40, rank=3, treatment_pattern="Block",
                            treatment_level=0.2, sigma_unit_scale=1.0,
                            sigma_time_scale=0.5, seed=5)
   baseline_dependent = generate(
       N=50, T=40, rank=3, normalize_M=True, treatment_pattern="Block",
       treatment_level=0.2, baseline_dependent=True, seed=6,
   )
   for O, Z, tau_true in (short, long, heavy_tails, counts, heterogeneous,
                          baseline_dependent, untreated, constant_effect):
       print(O.shape, Z.shape, tau_true)

Sensitivity and ablation
~~~~~~~~~~~~~~~~~~~~~~~~

Use ``run_ablation_grid`` to vary rank, unit heterogeneity, time heterogeneity
and noise one axis at a time. The rank sweep normalizes the baseline to unit
standard deviation. The output contains one row per setting, method and trial.

.. code-block:: python

   from causaltensor.analysis.synthetic_ablation import run_ablation_grid

   ablation = run_ablation_grid(
       N=30, T=25, pattern="Block", methods=["OLS_DID"],
       trials=2, seed=0, verbose=False,
   )
   print(ablation.groupby(["axis", "axis_value"])["error"].mean())

Robustness across data-generating processes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``run_robustness`` to compare the reference process with AR(1), Student-t,
Poisson and baseline-dependent effects across supported assignment patterns.
The table records true and estimated ATT and relative error for each trial.

.. code-block:: python

   from causaltensor.analysis.synthetic_robustness import run_robustness

   robustness = run_robustness(
       N=30, T=25, methods=["OLS_DID"], trials=2, seed=0, verbose=False,
   )
   print(robustness.groupby(["dgp", "pattern"])["error"].mean())

Computational profiling
~~~~~~~~~~~~~~~~~~~~~~~

``run_load_test`` measures runtime and incremental peak memory across panel
sizes. Start with small grids because large panels can be expensive.

.. code-block:: python

   from causaltensor.analysis.load_tests import run_load_test, aggregate_trials

   trials = run_load_test(N_sizes=[20], T_sizes=[30], methods=["OLS_DID"],
                          n_reps=2, verbose=False)
   print(aggregate_trials(trials))

The aggregated table reports mean fit time ``time_s``, incremental peak
memory ``rss_fit_peak_mb``, relative error and counts of successful,
timed-out, memory-limited and failed trials. Use ``timeout_s`` and
``memory_limit_mb`` to cap individual runs. When running profiling from a
Python script on Windows, call it under an ``if __name__ == "__main__":`` guard.
