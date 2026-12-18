Real Panel Estimation
=====================

**Notebook:** ``tutorials/01_real_observed_panels.ipynb``

The guide loads the California smoking panel and estimates treatment effects
with the seven panel estimators. Rows of ``O`` and ``Z`` are units and columns
are periods. ``Z`` marks treated observations.

.. code-block:: python

   from causaltensor.datasets import PanelDataset
   from causaltensor.real import fit

   panel = PanelDataset.from_builtin("smoking")
   result = fit(panel.O, panel.Z, "OLS_DID")
   print(result.tau)
   result.summary()

The notebook also demonstrates covariate adjustment, available inference,
and counterfactual plots. External datasets require a local directory passed
as ``datasets_path`` to ``PanelDataset.from_builtin``.

See :doc:`/api` and :doc:`04_inspecting_results` for result details.
