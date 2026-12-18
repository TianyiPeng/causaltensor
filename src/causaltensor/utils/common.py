# SPDX-License-Identifier: Apache-2.0
"""
Common utilities shared across analysis modules.

These functions are used by both semi_synthetic (experiment runner) and
real_dataset_report (observed-data report), and any future analysis modules.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from causaltensor.cauest.CovariancePCA import CovariancePCAPanelSolver
from causaltensor.cauest.DebiasConvex import DCPanelSolver
from causaltensor.cauest.DID import DIDPanelSolver
from causaltensor.cauest.MCNNM import MCNNMPanelSolver
from causaltensor.cauest.OLSSyntheticControl import OLSSCPanelSolver
from causaltensor.cauest.SDID import SDIDPanelSolver
from causaltensor.cauest.TCBaseline import TCBaselinePanelSolver

# Estimator string keys for CSVs, plots, CLI, and :func:`~causaltensor.real.estimate.estimate`.
CANONICAL_ESTIMATOR_METHODS: tuple[str, ...] = (
    "DCPR",
    "MC_NNM_CV",
    "CovPCA",
    "OLS_DID",
    "SDID",
    "SC",
    "RSC",
    "TC_BASELINE",
)


def extract_treatment_info_from_Z(Y_df: pd.DataFrame, Z_df: pd.DataFrame | None):
    """
    Derive treated states and treatment start times as integer indices from Z_df.

    Works for any dataset that provides a treatment matrix, including datasets
    with multiple treated units or staggered adoption.

    Parameters
    ----------
    Y_df : pd.DataFrame
        Outcome panel (entity × time).
    Z_df : pd.DataFrame or None
        Binary treatment indicator panel (same shape as Y_df); 1 = treated.

    Returns
    -------
    treated_states : list of int
        Row integer positions in Y_df.values that are ever treated.
        Empty list if Z_df is None or all zeros (no observed treatment).
    treat_start_years : list of int
        Column integer positions of the first treatment period for each
        treated state (same order as treated_states).
        Empty list when treated_states is empty.
    """
    if Z_df is None or not Z_df.values.any():
        return [], []
    Z = Z_df.values
    treated_mask = Z.any(axis=1)
    treated_states = list(np.where(treated_mask)[0])
    treat_start_years = [int(np.argmax(Z[i, :])) for i in treated_states]
    return treated_states, treat_start_years


def treated_states_and_starts_from_Z(Z: np.ndarray) -> tuple[list[int], list[int]]:
    """
    Derive treated row indices and first-treated column indices from a binary mask.

    Same indexing convention as :func:`extract_treatment_info_from_Z`, but for a
    NumPy array ``Z`` (rows = units, columns = time).
    """
    treated_mask = np.asarray(Z, dtype=float).any(axis=1)
    treated_states = list(np.where(treated_mask)[0])
    treat_start_years = [int(np.argmax(Z[i, :])) for i in treated_states]
    return treated_states, treat_start_years


def fit_panel(method_name, O, Z, *, X=None, suggest_r=None, **options):
    """Fit a panel estimator and return its result. Options are passed to fit()."""
    from causaltensor.cauest.RobustSyntheticControl import RSCPanelSolver

    O = np.asarray(O, dtype=float)
    Z = np.asarray(Z, dtype=float)
    if O.ndim != 2 or O.shape != Z.shape:
        raise ValueError("O and Z must be equally shaped 2D panels.")
    if method_name == "DCPR":
        options.setdefault("method", "convex")
        return DCPanelSolver(O, Z, X=X).fit(suggest_r=suggest_r, **options)
    if method_name == "MC_NNM_CV":
        return MCNNMPanelSolver(O, Z, X=X).fit(**options)
    if method_name == "CovPCA":
        return CovariancePCAPanelSolver(O, Z, X=X, suggest_r=-1 if suggest_r is None else suggest_r).fit(**options)
    if method_name == "OLS_DID":
        return DIDPanelSolver(O, Z, X=X).fit(**options)
    if method_name == "SDID":
        return SDIDPanelSolver(O, Z, X=X).fit(**options)
    if method_name == "SC":
        return OLSSCPanelSolver(O, Z, X=X, pval=options.pop("pval", False)).fit(**options)
    if method_name == "RSC":
        return RSCPanelSolver(O, Z, X=X, suggest_r=-1 if suggest_r is None else suggest_r).fit(**options)
    if method_name == "TC_BASELINE":
        if X is not None:
            raise ValueError("TC_BASELINE does not support covariates.")
        return TCBaselinePanelSolver(O, Z).fit(**options)
    raise ValueError(f"Unknown method: {method_name}")


def get_fit_result_from_method(method_name, O, Z, suggest_r=None, *, X=None, **options):
    """Return a fitted result and an error message on failure."""
    try:
        return fit_panel(method_name, O, Z, X=X, suggest_r=suggest_r, **options), None
    except Exception as e:
        return None, str(e)


def get_tau_from_method_with_error(method_name, O_syn, Z, *, X=None):
    """Return the treatment estimate and an error message on failure."""
    result, error = get_fit_result_from_method(method_name, O_syn, Z, X=X)
    return (np.nan if result is None else result.tau), error


def get_tau_from_method(method_name, O_syn, Z):
    """Return the treatment estimate, printing a warning on failure."""
    tau, error = get_tau_from_method_with_error(method_name, O_syn, Z)
    if error is not None:
        print(f"    Warning: {method_name} failed with error: {error}")
    return tau
