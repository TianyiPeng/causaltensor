Semi-Synthetic Benchmarks
=========================

**Notebook:** ``tutorials/03_semi_synthetic_benchmarks.ipynb``

The guide uses the Basque panel to demonstrate ATT benchmarking, A/A tests,
empirical power with Wilson intervals and covariate-based CATE evaluation.

.. code-block:: python

   from causaltensor.datasets import PanelDataset
   from causaltensor.semi_synthetic import run_experiment

   panel = PanelDataset.from_builtin("basque")
   results = run_experiment(panel.O, panel.Z, treatment_levels=[0.1],
                            patterns=["Block"], n_trials=3, seed=0)

See the notebook for power curves and subgroup comparisons.
