Inspecting Result Objects
=========================

**Notebook:** ``tutorials/04_inspecting_results.ipynb``

The guide compares all seven estimators on a synthetic panel. It demonstrates
available standard errors, normal intervals, unit placebo p-values, fit
diagnostics, model internals and covariate adjustment.

.. code-block:: python

   from causaltensor.synthetic import generate
   from causaltensor.real import fit

   O, Z, _ = generate(N=40, T=30, treatment_pattern="Block", seed=42)
   result = fit(O, Z, "DCPR")
   result.summary()
   print(result.std_tau, result.normal_ci(), result.normal_pvalue())

Inference depends on the estimator and design. Unit bootstrap inference
requires sufficient treated units. Placebo p-values for SC and RSC are
unit-level and approximate.

See :doc:`/api` and :doc:`01_real_observed_panels` for further details.
