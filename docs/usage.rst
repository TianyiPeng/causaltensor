Usage
=====

Installation
------------

Install CausalTensor with Python 3.10 or later:

.. code-block:: console

   python -m pip install causaltensor

Quick start
-----------

Here a block of units receives treatment from column index 15. Rows represent units
and columns represent periods. The treatment mask is 1 for treated cells.

.. code-block:: python

   import numpy as np
   from causaltensor.real import fit

   rng = np.random.default_rng(0)
   O = rng.normal(size=(20, 30))
   Z = np.zeros_like(O)
   Z[:4, 15:] = 1
   O = O + 0.5 * Z

   result = fit(O, Z, "OLS_DID")
   result.summary()
   print(result.tau, result.baseline.shape)

The result contains the estimated ATT and fitted counterfactual panel.
Inference outputs depend on the estimator and options; see :doc:`estimators`.
For scalar estimates from several methods, use

.. code-block:: python

   from causaltensor.real import estimate

   print(estimate(O, Z, ["OLS_DID", "SDID"]))

Next steps
----------

* :doc:`datasets` explains panel preparation and available datasets.
* :doc:`estimators` covers treatment patterns, covariates and inference.
* :doc:`evaluation` covers simulation, A/A, power, heterogeneous effects and profiling.
* :doc:`tutorials/01_real_observed_panels` walks through an observed panel.
* :doc:`tutorials/02_synthetic_dgp` explores synthetic data generation.
* :doc:`tutorials/03_semi_synthetic_benchmarks` demonstrates benchmarking.
* :doc:`tutorials/04_inspecting_results` shows result summaries and plots.
* :doc:`api` lists solver and utility interfaces.
