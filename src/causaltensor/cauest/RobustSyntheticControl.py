# SPDX-License-Identifier: Apache-2.0
"""
Robust synthetic control (Abadie et al.–style): low-rank denoising on donor units
followed by linear extrapolation for treated trajectories.

Convention: ``O`` and ``Z`` are ``(N, T)`` — units × time — consistent with
``robust_synthetic_control`` usage elsewhere in the package.
"""

import numpy as np

from causaltensor.cauest.panel_solver import PanelSolver
from causaltensor.cauest.result import Result


def stagger_pattern_RSC(O, Z, suggest_r=1):
    """
    Variant that builds a rank-``suggest_r`` approximation from never-treated
    units (donors) and projects treated units onto that subspace.

    Parameters
    ----------
    O : ndarray, shape (N, T)
        Outcome panel.
    Z : ndarray, shape (N, T)
        Treatment indicators (1 after adoption).
    suggest_r : int, optional
        Rank for the truncated SVD step.

    Returns
    -------
    Mhat : ndarray, shape (N, T)
        Fitted counterfactual mean.
    tau : float
        Average treatment effect on the treated (ATT), weighted by ``Z``.
    """
    starting_time = O.shape[1] - np.sum(Z, axis=1).astype(int)
    donor_units = np.arange(O.shape[0])[starting_time == O.shape[1]]
    if len(donor_units) == 0:
        raise ValueError("No donor units (never-treated rows) for stagger_pattern_RSC.")

    M = O[donor_units, :]

    u, s, vh = np.linalg.svd(M, full_matrices=False)
    r = int(suggest_r)
    if r < 1 or r > len(s):
        raise ValueError(
            f"suggest_r must satisfy 1 <= suggest_r <= min(N_donor, T); got suggest_r={suggest_r!r} with {len(s)} singular values."
        )
    Mnew = (u[:, :r] * s[:r]).dot(vh[:r, :])
    Mhat = np.zeros_like(O)
    Mhat[donor_units, :] = Mnew

    treat_rows = [i for i in range(O.shape[0]) if starting_time[i] < O.shape[1]]
    for i in treat_rows:
        start = starting_time[i]
        coef = np.linalg.pinv(Mnew[:, :start].T).dot(O[i, :start].T)
        Mhat[i, :] = Mnew.T.dot(coef)

    tau = np.sum(Z * (O - Mhat)) / np.sum(Z)
    return Mhat, tau


def robust_synthetic_control(O, Z, suggest_r=-1):
    """
    Robust synthetic control with optional cross-validation over the SVD rank.

    Donors are units that are never treated. A rank-``r`` approximation of the
    donor panel is built; treated units are fit by regression on pre-treatment
    columns. If ``suggest_r == -1``, ``r`` minimizes the error on the second
    half of each treated pre-period, with weights fit only on the first half.
    The search stops when the remaining singular-value mass falls below 3%.

    Parameters
    ----------
    O : ndarray, shape (N, T)
        Outcome panel (units × time).
    Z : ndarray, shape (N, T)
        Treatment matrix; ``Z[i, t] = 1`` when unit ``i`` is treated at time
        ``t``.
    suggest_r : int, optional
        Fixed rank if ``>= 1``. Use ``-1`` (default) to select ``r`` by CV.

    Returns
    -------
    Mhat : ndarray, shape (N, T)
        Fitted counterfactuals.
    tau : float
        ATT: ``sum(Z * (O - Mhat)) / sum(Z)``.

    Raises
    ------
    ValueError
        If there are no treated units, treatment starts at the first period
        (no pre-period), singular values are empty, or ``suggest_r`` is invalid.
    """
    treat_units = np.where(np.any(Z == 1, axis=1))[0]
    treat_set = set(treat_units.tolist())

    if len(treat_units) == 0:
        raise ValueError("No treated units found in Z (need at least one row with some Z==1).")

    # Per-unit treatment start times 
    starting_times = np.array([
        int(np.where(Z[i, :] == 1)[0][0])
        for i in treat_units
    ])

    if int(np.min(starting_times)) == 0:
        raise ValueError("Treatment starts at t=0 for at least one treated unit; need a positive pre-treatment window.")

    donor_units = [i for i in range(O.shape[0]) if i not in treat_set]

    if len(donor_units) == 0:
        raise ValueError("No donor (never-treated) units available.")

    M = O[donor_units, :]

    u, s, vh = np.linalg.svd(M, full_matrices=False)
    if len(s) == 0:
        raise ValueError("SVD produced no singular values (empty donor panel?).")

    def donor_fit(r, end_times):
        r = int(min(max(r, 1), len(s)))
        Mnew = (u[:, :r] * s[:r]).dot(vh[:r, :])
        Mhat = np.zeros_like(O)
        Mhat[donor_units, :] = Mnew
        for idx, i in enumerate(treat_units):
            end = int(end_times[idx])
            coef = np.linalg.pinv(Mnew[:, :end].T).dot(O[i, :end])
            Mhat[i, :] = Mnew.T.dot(coef)
        return Mhat

    if suggest_r == -1:
        energy = float(np.sum(s))
        if energy <= 0:
            raise ValueError("Sum of singular values is zero; cannot run rank CV.")

        train_ends = np.array([int(st / 2 + 0.5) for st in starting_times])
        opt_mse = np.inf
        opt_r = 1
        for r in range(1, len(s)):
            if (np.sum(s[r - 1:]) / energy) <= 0.03:
                break
            fitted = donor_fit(r, train_ends)
            mse = 0.0
            for idx, i in enumerate(treat_units):
                train_end = int(train_ends[idx])
                start_i = int(starting_times[idx])
                mse += np.sum((fitted[i, train_end:start_i] - O[i, train_end:start_i]) ** 2)
            if mse < opt_mse:
                opt_mse = mse
                opt_r = r
    else:
        opt_r = int(suggest_r)
        if opt_r < 1 or opt_r > len(s):
            raise ValueError(
                f"suggest_r must be in [1, {len(s)}] or -1 for CV; got {suggest_r!r}."
            )

    mhat = donor_fit(opt_r, starting_times)
    tau = np.sum(Z * (O - mhat)) / np.sum(Z)
    return mhat, tau


class RSCResult(Result):
    """Result container for :class:`RSCPanelSolver`."""

    def __init__(self, baseline=None, tau=None, individual_te=None):
        super().__init__(baseline=baseline, tau=tau)
        self.M = baseline  # fitted counterfactual panel
        self.individual_te = individual_te

    def _summary_internals(self):
        import numpy as _np
        lines = []
        if self.M is not None:
            lines.append(f"{'rank(M)':<24s}: {int(_np.linalg.matrix_rank(self.M))}")
        if self.individual_te and len(self.individual_te[0]) >= 3:
            lines.append("per-unit placebo p-values:")
            for unit, tau, pval in self.individual_te:
                lines.append(f"  unit {unit}: tau={tau:.4g}  p={pval:.4g}")
        return lines


class RSCPanelSolver(PanelSolver):
    """
    Robust Synthetic Control estimator.

    Builds a low-rank donor-panel approximation via truncated SVD and projects
    treated units onto the donor subspace using their individual pre-treatment
    periods.  Both block treatment (single common adoption date) and staggered
    adoption (unit-specific onset times) are supported.
    Rank ``r`` is either supplied or chosen by pre-period cross-validation.

    Parameters
    ----------
    O : ndarray, shape (N, T)
        Observed outcome panel (units × time).
    Z : ndarray, shape (N, T)
        Binary treatment mask (1 = treated).  Block and staggered patterns
        are both supported.
    X : ndarray, shape (N, T, K), optional
        Covariates projected out using never-treated donors before RSC.
    suggest_r : int, optional
        Fixed SVD rank if ``>= 1``; use ``-1`` (default) for CV.

    Examples
    --------
    >>> solver = RSCPanelSolver(O, Z)
    >>> result = solver.fit()
    >>> result.tau        # ATT estimate
    >>> result.baseline   # fitted counterfactual panel
    """

    def __init__(self, O, Z, suggest_r=-1, X=None):
        self.O = np.asarray(O, dtype=float)
        self.Z = np.asarray(Z, dtype=float)
        self.suggest_r = suggest_r
        self.X = None if X is None else np.asarray(X, dtype=float)

    def fit(self, pval=False):
        """
        Run the RSC algorithm.

        Returns
        -------
        RSCResult
            ``.tau``     — ATT estimate (float)
            ``.baseline`` / ``.M`` — fitted counterfactual panel (ndarray)

        Set ``pval=True`` for approximate unit-level in-space placebo p-values.
        """
        O = self.O
        adjustment = 0
        if self.X is not None:
            donors = np.all(self.Z == 0, axis=1)
            beta = np.linalg.lstsq(self.X[donors].reshape(-1, self.X.shape[-1]), O[donors].ravel(), rcond=None)[0]
            adjustment = self.X @ beta
            O = O - adjustment
        Mhat, tau = robust_synthetic_control(O, self.Z, suggest_r=self.suggest_r)
        Mhat = Mhat + adjustment
        res = RSCResult(baseline=Mhat, tau=tau)
        res.O = self.O
        res.Z = self.Z
        if pval:
            res.individual_te = self.placebo_test(Mhat)
            res.inference_method = "unit placebo p-values (approximate)"
        return res

    def placebo_test(self, baseline):
        """Rank each unit's post/pre MSPE against leave-one-out donor placebos."""
        def ratio(gap, start):
            pre = np.mean(gap[:start] ** 2)
            post = np.mean(gap[start:] ** 2)
            return post / pre if pre else (np.inf if post else 0.0)

        donors = np.where(np.all(self.Z == 0, axis=1))[0]
        results, placebos = [], {}
        for unit in np.where(np.any(self.Z != 0, axis=1))[0]:
            start = int(np.where(self.Z[unit] != 0)[0][0])
            if start not in placebos:
                scores = []
                for donor in donors:
                    idx = np.append(donors[donors != donor], donor)
                    z = np.zeros((len(idx), self.O.shape[1]))
                    z[-1, start:] = 1
                    X = None if self.X is None else self.X[idx]
                    fit = RSCPanelSolver(self.O[idx], z, suggest_r=self.suggest_r, X=X).fit()
                    scores.append(ratio(self.O[donor] - fit.baseline[-1], start))
                placebos[start] = np.asarray(scores)
            gap = self.O[unit] - baseline[unit]
            tau = np.sum(self.Z[unit] * gap) / np.sum(self.Z[unit])
            score = ratio(gap, start)
            p = (1 + np.sum(placebos[start] >= score)) / (1 + len(donors))
            results.append([unit, tau, float(p)])
        return results
