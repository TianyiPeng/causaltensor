Panel data and datasets
=======================

CausalTensor represents a panel with an outcome matrix, a treatment mask and
optional covariates. Use ``PanelDataset`` to preserve unit and time labels
while preparing data for an estimator.

Panel representation
--------------------

.. list-table::
   :header-rows: 1
   :widths: 15 27 58

   * - Input
     - Shape
     - Meaning
   * - ``O``
     - ``(N, T)``
     - Observed outcome for N units over T periods
   * - ``Z``
     - ``(N, T)``
     - 1 for a treated unit-period, 0 otherwise
   * - ``X``
     - ``(N, K)`` in PanelDataset
     - K unit-level covariates

Some solvers also accept time-varying covariates of shape ``(N, T, K)``
directly. Check the estimator guide for the appropriate shape. Align units
and times across inputs before fitting.

Preparing your own data
-----------------------

For a long table, specify the unit, time, outcome and optional treatment
columns. Each unit-time pair must be unique. Optional ``covar_cols`` are
aggregated to unit-level means after duplicate unit-covariate rows are removed.

.. code-block:: python

   import pandas as pd
   from causaltensor.datasets import PanelDataset

   data = pd.DataFrame({
       "state": ["A", "A", "B", "B"],
       "year": [2020, 2021, 2020, 2021],
       "sales": [10., 13., 11., 12.],
       "treated": [0, 1, 0, 0],
       "population": [100., 100., 120., 120.],
   })
   panel = PanelDataset.from_long(
       data, unit_col="state", time_col="year", outcome_col="sales",
       treat_col="treated", covar_cols=["population"],
   )
   print(panel.unit_index, panel.time_index)
   O, Z, X = panel.to_matrices()

For wide DataFrames, use unit labels as the index and times as columns.
The optional covariate DataFrame has units as its index and features as columns.

.. code-block:: python

   O_df = data.pivot(index="state", columns="year", values="sales")
   Z_df = data.pivot(index="state", columns="year", values="treated")
   panel_wide = PanelDataset.from_dataframes(O_df, Z_df)

For arrays, supply labels if you have them. Without labels, indices are
integer positions.

.. code-block:: python

   panel_array = PanelDataset.from_arrays(
       O, Z, X, unit_index=panel.unit_index, time_index=panel.time_index,
   )

Loading example panels
----------------------

List the registered names with ``available_datasets()``. The smoking panel
ships with the package and includes a treatment mask for California's
Proposition 99 intervention.

.. code-block:: python

   from causaltensor.datasets import PanelDataset, available_datasets
   from causaltensor.cauest import DIDPanelSolver

   print(available_datasets())
   smoking = PanelDataset.from_builtin("smoking")
   print(smoking.O.shape, smoking.unit_index)
   result = DIDPanelSolver(smoking.O, smoking.Z).fit()
   result.summary()

For datasets requiring external files, place the named file in a local
directory and pass ``datasets_path`` to ``from_builtin``. Follow the original
provider's access and usage terms. Some panels have no observed intervention;
supply a justified treatment mask or use them as baselines for
:doc:`evaluation`.

Dataset catalog
---------------

.. list-table::
   :header-rows: 1
   :widths: 27 29 19 25

   * - Identifier
     - Outcome or application
     - Treatment mask
     - Availability
   * - smoking
     - Cigarette sales, California
     - Yes
     - Bundled
   * - basque
     - GDP per capita, Basque Country
     - Yes
     - Bundled
   * - german_reunification
     - GDP, West Germany
     - Yes
     - External: german_reunification.csv
   * - texas
     - Prison reform, ``bmprate``
     - Yes
     - External: texas.rda
   * - pwt
     - Real GDP expenditure, countries
     - No intervention (zero mask)
     - Bundled: PWT.csv
   * - pwt_spain_eu
     - Real GDP expenditure, Spain
     - Yes
     - Bundled PWT
   * - pwt_chile_trade
     - Real GDP output, Chile
     - Yes
     - Bundled PWT
   * - pwt_korea_democracy
     - Real GDP expenditure, Korea
     - Yes
     - Bundled PWT
   * - pwt_norway_oil
     - Real GDP expenditure, Norway
     - Yes
     - Bundled PWT
   * - retailrocket
     - Item interaction counts
     - No
     - External: retailrocket_filtered.csv
   * - dunnhumby
     - Product sales value
     - Promotion
     - External: dunnhumby_filtered.csv
   * - movielens
     - Movie rating counts
     - No
     - External: movielens.data
   * - jsa_dc
     - Quarterly earnings
     - Yes
     - External: jsapubdc.dta

Bundled PWT panels are derived from the
`Penn World Table <https://www.rug.nl/ggdc/productivity/pwt/>`_.
The smoking, Basque, German reunification, Texas and PWT loaders also return
unit-level covariates in ``X``. Inspect ``panel.X`` and the loader source for the
features included in each panel.
The smoking and Basque panels follow Abadie et al. (2010) and
Abadie and Gardeazabal (2003), respectively. Consult the
`dataset loader source <https://github.com/TianyiPeng/causaltensor/blob/main/src/causaltensor/datasets/dataset_loader.py>`_
for preprocessing and source information. External files may require
preprocessing to match the filenames and columns expected by the loader.

Official sources include
`MovieLens <https://grouplens.org/datasets/movielens/100k/>`_,
`dunnhumby <https://www.dunnhumby.com/source-files/>`_ and the
`D.C. job search assistance study <https://www.upjohn.org/data-tools/employment-research-data-center/assisting-unemployment-insurance-claimants-long-term-impact-job-search-assistance-demonstration>`_.
Review the provider's terms before downloading or redistributing data.

External data sources
~~~~~~~~~~~~~~~~~~~~~

* **German reunification** — The data behind Abadie, Diamond and Hainmueller
  (2015), `Comparative Politics and the Synthetic Control Method
  <https://onlinelibrary.wiley.com/doi/10.1111/ajps.12116/abstract>`_.
  The article links to its replication archive. Prepare the CSV with the
  columns expected by the CausalTensor loader.
* **Texas** — The `causaldata package <https://cran.r-project.org/package=causaldata>`_
  documents the Texas prison-capacity panel used in Cunningham's
  `Causal Inference: The Mixtape <https://mixtape.scunning.com/>`_.
  The CausalTensor loader expects an R data file with additional columns
  including ``bmprate`` and ``capacity_operational``. Check the source
  version and columns before loading.
* **RetailRocket** — The `RetailRocket recommender system dataset
  <https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset>`_
  contains raw events. Prepare ``retailrocket_filtered.csv`` with the
  columns expected by the loader.
* **Dunnhumby** — Obtain the Complete Journey data from
  `dunnhumby Source Files <https://www.dunnhumby.com/source-files/>`_.
  The loader expects a prepared ``dunnhumby_filtered.csv``.
* **MovieLens** — Obtain `MovieLens 100K
  <https://grouplens.org/datasets/movielens/100k/>`_ and provide the
  ratings file as ``movielens.data``.
* **JSA DC** — See the `Upjohn Institute's D.C. job search assistance
  demonstration <https://www.upjohn.org/data-tools/employment-research-data-center/assisting-unemployment-insurance-claimants-long-term-impact-job-search-assistance-demonstration>`_.
  The loader expects ``jsapubdc.dta``.

These sources may use different file formats or variable names from the
prepared files. See the loader for the exact columns used.

Preparation utilities
---------------------

Preparation methods return a new panel. ``align()`` orders or subsets units
and times to match supplied labels. ``balance()`` removes entirely missing
rows and columns; it does not guarantee a fully observed panel.

.. code-block:: python

   aligned = panel.align()
   balanced = aligned.balance()

``impute()`` fills missing outcomes using the selected strategy. Consider
whether imputation would introduce information from treated periods into
the counterfactual. The example uses forward fill within each unit.

.. code-block:: python

   from causaltensor.datasets.panel_dataset import ImputeOptions

   filled = balanced.impute(ImputeOptions(strategy="ffill", axis="time"))

``scale()`` transforms outcomes by time column. Scaling changes the units of
the treatment effect, so retain the original panel for interpretation.

.. code-block:: python

   from causaltensor.datasets.panel_dataset import ScaleOptions

   scaled = panel.scale(ScaleOptions(strategy="standard"))
   print(scaled.O.shape)

