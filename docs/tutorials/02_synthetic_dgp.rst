Synthetic Data Generation
=========================

**Notebook:** ``tutorials/02_synthetic_dgp.ipynb``

Generate panels with known treatment effects, vary assignment patterns and
noise distributions, and compare estimators against the true ATT. The guide
also demonstrates heterogeneous effects and normalized baselines.

.. code-block:: python

   from causaltensor.synthetic import generate

   O, Z, tau_true = generate(N=40, T=50, rank=3, treatment_pattern="Block",
                             treatment_level=0.3, seed=42)
