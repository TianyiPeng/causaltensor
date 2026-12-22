API Reference
=============

This page lists the callable interfaces and their signatures. See
:doc:`estimators` for method selection and inference, :doc:`datasets` for
panel preparation, and :doc:`evaluation` for benchmarking workflows.

.. contents::
   :local:
   :depth: 2

Estimation
----------

Use ``fit`` to obtain a result object, or ``estimate`` for scalar ATT
estimates. Both accept an outcome matrix ``O``, a treatment mask ``Z``
and optional covariates ``X``.

.. autofunction:: causaltensor.real.fit

.. autofunction:: causaltensor.real.estimate

Estimator classes
-----------------

Each solver takes ``O`` and ``Z`` at construction and exposes a ``fit``
method. The signatures below describe method-specific options.

Difference-in-differences
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: causaltensor.cauest.DID.DIDPanelSolver
   :members: fit
   :show-inheritance:

Synthetic difference-in-differences
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: causaltensor.cauest.SDID.SDIDPanelSolver
   :members: fit
   :show-inheritance:

De-biased convex panel regression
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: causaltensor.cauest.DebiasConvex.DCPanelSolver
   :members: fit
   :show-inheritance:

Matrix completion with nuclear norm minimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: causaltensor.cauest.MCNNM.MCNNMPanelSolver
   :members: fit
   :show-inheritance:

Covariance PCA
~~~~~~~~~~~~~~

.. autoclass:: causaltensor.cauest.CovariancePCA.CovariancePCAPanelSolver
   :members: fit
   :show-inheritance:

Synthetic control
~~~~~~~~~~~~~~~~~

.. autoclass:: causaltensor.cauest.OLSSyntheticControl.OLSSCPanelSolver
   :members: fit
   :show-inheritance:

Robust synthetic control
~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: causaltensor.cauest.RobustSyntheticControl.RSCPanelSolver
   :members: fit
   :show-inheritance:

Auxiliary benchmarking baseline
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: causaltensor.cauest.TCBaseline.TCBaselinePanelSolver
   :members: fit
   :show-inheritance:

Results
-------

Result objects expose the estimated ATT, fitted baseline, diagnostics and
available inference. Estimator-specific fields depend on the solver.

.. autoclass:: causaltensor.cauest.result.Result
   :members:
   :show-inheritance:

Datasets
--------

.. autofunction:: causaltensor.datasets.available_datasets

.. autofunction:: causaltensor.datasets.load_dataset

.. autoclass:: causaltensor.datasets.panel_dataset.PanelDataset
   :members:
   :show-inheritance:

Synthetic data
--------------

.. autofunction:: causaltensor.synthetic.dgp.generate

Semi-synthetic evaluation
-------------------------

.. autofunction:: causaltensor.semi_synthetic.experiment.run_experiment

.. autofunction:: causaltensor.semi_synthetic.aa_test.run_aa_test

.. autofunction:: causaltensor.semi_synthetic.empirical_power.empirical_critical_abs_tau

.. autofunction:: causaltensor.semi_synthetic.empirical_power.run_empirical_power_grid

.. autofunction:: causaltensor.semi_synthetic.cate.run_cate

Synthetic evaluation
--------------------

.. autofunction:: causaltensor.analysis.synthetic_ablation.run_ablation_grid

.. autofunction:: causaltensor.analysis.synthetic_robustness.run_robustness

.. autofunction:: causaltensor.analysis.load_tests.run_load_test

.. autofunction:: causaltensor.analysis.load_tests.aggregate_trials
