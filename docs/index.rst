CausalTensor
============

CausalTensor is a Python toolkit for estimating treatment effects from panel data
and benchmarking estimators under controlled assignments. It brings seven
estimators, covariate adjustment and method-specific inference into a common
workflow. Inference options vary by estimator.

Start with :doc:`usage` for installation and a first fit. Use
:doc:`estimators` to choose a method, :doc:`datasets` to discover example panels,
and :doc:`evaluation` for real observed, semi-synthetic and synthetic workflows.

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   usage
   estimators
   datasets
   evaluation

.. toctree::
   :maxdepth: 1
   :caption: Tutorials

   tutorials/01_real_observed_panels
   tutorials/02_synthetic_dgp
   tutorials/03_semi_synthetic_benchmarks
   tutorials/04_inspecting_results

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api
   changelog
