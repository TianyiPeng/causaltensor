# SPDX-License-Identifier: Apache-2.0
import numpy as np
import causaltensor.utils.linalg as util
from causaltensor.utils.linalg import transform_to_3D
from causaltensor.cauest.result import Result
from causaltensor.cauest.panel_solver import PanelSolver


def _mp_median(beta):
    """Median of the Marchenko-Pastur eigenvalue law at aspect ratio ``beta``."""
    beta = float(beta)
    a = (1.0 - np.sqrt(beta)) ** 2
    b = (1.0 + np.sqrt(beta)) ** 2
    lo = a if a > 0 else b * 1e-8

    def cdf(x):
        xs = np.linspace(lo, x, 400)
        dens = np.sqrt(np.maximum((b - xs) * (xs - lo), 0.0)) / (2 * np.pi * beta * xs)
        return float(np.sum((dens[:-1] + dens[1:]) * 0.5 * np.diff(xs)))

    hi = b
    left = lo
    for _ in range(40):
        mid = 0.5 * (left + hi)
        if cdf(mid) < 0.5:
            left = mid
        else:
            hi = mid
    return 0.5 * (left + hi)


def _gavish_donoho_rank(s, shape):
    """Rank of singular values above the Gavish-Donoho noise bulk."""
    s = np.asarray(s, dtype=float)
    med = float(np.median(s))
    if med <= 0 or min(shape) < 1:
        return 1
    n, p = shape
    beta = min(n, p) / max(n, p)
    lam = np.sqrt(2 * (beta + 1) + 8 * beta / (beta + 1 + np.sqrt(beta ** 2 + 14 * beta + 1)))
    thresh = lam * med / np.sqrt(_mp_median(beta))
    return max(int(np.sum(s >= thresh)), 1)


def _energy_rank(s, spectrum_cut):
    """Largest rank whose cumulative squared energy stays within ``1 - spectrum_cut``."""
    s = np.asarray(s, dtype=float)
    total = float(np.sum(s**2))
    if total <= 0 or len(s) == 0:
        return 1
    ratios = np.cumsum(s**2) / total
    return max(int(np.sum(ratios <= 1.0 - float(spectrum_cut))), 1)


class DCResult(Result):
    def __init__(self, baseline=None, tau=None, std=None, return_tau_scalar=False):
        super().__init__(baseline=baseline, tau=tau, return_tau_scalar=return_tau_scalar,
                         std_tau=std,
                         inference_method="sandwich SE" if std is not None else None)
        self.std = std
        self.M = baseline  # for backward compatibility

    def _summary_internals(self):
        lines = []
        if self.M is not None:
            lines.append(f"{'rank(M)':<24s}: {int(np.linalg.matrix_rank(self.M))}")
        return lines

class DCPanelSolver(PanelSolver):
    """
    De-biased Convex Panel Regression (DC-PR).

    Fits a low-rank baseline matrix ``M`` jointly with treatment effects ``tau``
    via nuclear-norm regularisation, then applies a closed-form debiasing
    correction (Farias, Li & Peng, 2021).

    Parameters
    ----------
    O : ndarray, shape (N, T)
        Observed outcome panel (units x time).
    Z : ndarray, shape (N, T) or (N, T, K) or list of ndarray
        Binary treatment mask(s).  A single 2-D array is treated as one
        treatment; a 3-D array or list supports ``K`` simultaneous treatments
        (last dimension / list index = treatment index).
    X : ndarray, shape (N, T, P), optional
        Covariates projected out on untreated cells. Adjusted fits do not report SEs.
    suggest_r : int or None, optional
        If provided, fix the baseline rank to this value instead of selecting
        it automatically from the spectrum.  ``None`` (default) triggers
        automatic rank selection via :meth:`fit`.

    References
    ----------
    Farias, V., Li, A., & Peng, T. (2021). Learning treatment effects in panels
    with general intervention patterns. *NeurIPS 34*, 14001-14013.

    Examples
    --------
    >>> solver = DCPanelSolver(O, Z)
    >>> result = solver.fit()
    >>> result.tau       # ATT estimate (float or array for K treatments)
    >>> result.baseline  # low-rank counterfactual panel (N x T)
    >>> result.std       # sandwich standard deviation
    """

    def __init__(self, O=None, Z=None, suggest_r=None, X=None):
        super().__init__(Z)
        self.O = O
        self._Z_raw = np.asarray(Z, dtype=float)
        self.Z = transform_to_3D(Z)  # Z is (n1 x n2 x num_treat) numpy array
        self.suggest_R = suggest_r
        self.X_cov = None if X is None else np.asarray(X, dtype=float)
        self.small_index, self.X, self.Xinv = self.prepare_OLS()


    def prepare_OLS(self):
        ### Select non-zero entries for OLS (optmizing sparsity of Zs)
        small_index = (np.sum(np.abs(self.Z) > 1e-9, axis=2) > 0)
        X = self.Z[small_index, :].astype(float) # small X
        ## X.shape = (#non_zero entries of Zs, num_treat)
        Xinv = np.linalg.inv(X.T @ X)
        return small_index, X, Xinv  

    def fit(self, suggest_r=None, auto_rank=True, spectrum_cut=0.002, method='auto', method_non_neg=None):
        """
        Estimate the treatment effect via DC-PR.

        Parameters
        ----------
        suggest_r : int or None, optional
            Baseline rank.  Overrides the value passed at construction.
            If ``None`` and ``auto_rank=True``, rank is the minimum of the
            Gavish-Donoho rank and the energy rank. The Gavish-Donoho rank
            counts singular values of ``O`` above the noise bulk, with the
            noise level equal to the median singular value. The energy rank is
            the largest rank whose cumulative squared energy stays within
            ``1 - spectrum_cut``, and is at least 1.
        auto_rank : bool, optional
            Select rank automatically when ``suggest_r`` is not given (default
            ``True``).
        spectrum_cut : float, optional
            Variance tail excluded from the energy rank (default ``0.002``).
        method : {'auto', 'convex', 'non-convex'}, optional
            Optimisation strategy.  ``'auto'`` picks whichever of convex and
            non-convex gives a lower residual (default).
        method_non_neg : str or None, optional
            Non-negativity constraint method for ``M``; ``None`` disables it.

        Returns
        -------
        DCResult
            Result object.  Key attributes: ``tau`` (ATT scalar or array),
            ``baseline`` / ``M`` (de-biased counterfactual panel N x T),
            ``std`` (sandwich standard-deviation).
        """
        if self.X_cov is not None:
            controls = np.all(self.Z == 0, axis=2)
            beta = np.linalg.lstsq(self.X_cov[controls], np.asarray(self.O)[controls], rcond=None)[0]
            adjustment = self.X_cov @ beta
            solver = DCPanelSolver(np.asarray(self.O) - adjustment, self._Z_raw, suggest_r=self.suggest_R)
            fitted = solver.fit(suggest_r=suggest_r, auto_rank=auto_rank, spectrum_cut=spectrum_cut,
                                method=method, method_non_neg=method_non_neg)
            res = DCResult(baseline=fitted.baseline + adjustment, tau=fitted.tau, std=None)
            res.O = self.O
            res.Z = self._Z_raw
            return res

        if suggest_r is not None:
            M, tau, std = self.DC_PR_with_suggested_rank(suggest_r=suggest_r, method=method, method_non_neg=method_non_neg)
        elif auto_rank:
            M, tau, std = self.DC_PR_auto_rank(spectrum_cut=spectrum_cut, method=method, method_non_neg=method_non_neg)
        else:
            raise ValueError("Either suggest_r or auto_rank must be provided")

        res = DCResult(baseline=M, tau=tau, std=std)
        res.O = self.O
        res.Z = self._Z_raw
        return res

    def solve_tau(self, O):
        y = O[self.small_index] #select non-zero entries
        tau = self.Xinv @ (self.X.T @ y)
        return tau 

    def als(self, tau, eps, l=None, r=None, method_non_neg=None):
        for T in range(2000):
            M_new = self.O - np.tensordot(self.Z, tau,  axes=([2], [0]))
            #### SVD to find low-rank M
            if l:
                if method_non_neg:
                    M = util.non_negative_decomposition(M=M_new, l=l, method=method_non_neg)
                else:
                    M = util.SVD_soft(M_new, l)
            elif r:
                if method_non_neg:
                    M = util.non_negative_decomposition(M=M_new, r=r, method=method_non_neg)
                else:
                    M = util.SVD(M_new, r) #hard truncation

            #### OLS to get tau
            tau_new = self.solve_tau(self.O - M)

            #### Check convergence
            if (np.linalg.norm(tau_new - tau) < eps * np.linalg.norm(tau)):
                return M, tau
            tau = tau_new
        return M, tau
    
    def debias(self, M, tau, l):
        u, s, vh = util.svd_fast(M)
        r = np.sum(s / np.cumsum(s) >= 1e-6)
        u = u[:, :r]
        vh = vh[:r, :]

        PTperpZ = np.zeros_like(self.Z)
        for k in np.arange(self.Z.shape[2]):
            PTperpZ[:, :, k] = util.remove_tangent_space_component(u, vh, self.Z[:, :, k])

        D = np.zeros((self.Z.shape[2], self.Z.shape[2]))
        for k in np.arange(self.Z.shape[2]):
            for m in np.arange(k, self.Z.shape[2]):
                D[k, m] = np.sum(PTperpZ[:, :, k] * PTperpZ[:, :, m])
                D[m, k] = D[k, m]

        Delta = np.array([l * np.sum(self.Z[:, :, k]*(u.dot(vh))) for k in range(self.Z.shape[2])]) 

        tau_delta = np.linalg.pinv(D) @ Delta
        tau_debias = tau - tau_delta

        PTZ = self.Z - PTperpZ
        M_debias = M + l * u.dot(vh) + np.sum(PTZ * tau_delta.reshape(1, 1, -1), axis=2)
        return M_debias, tau_debias
    
    def projection_T_orthogonal(self, M):
        u, s, vh = np.linalg.svd(M, full_matrices = False)
        r = np.sum(s / np.cumsum(s) >= 1e-6)
        u = u[:, :r]
        vh = vh[:r, :]
        PTperpZ = (np.eye(u.shape[0]) - u.dot(u.T)).dot(self.Z).dot(np.eye(vh.shape[1]) - vh.T.dot(vh))
        return PTperpZ

    def DC_PR_with_l(self, l, initial_tau = None, eps = 1e-6, method_non_neg=None):
        """
        De-biased Convex Panel Regression with the regularizer l. 

        Parameters
        -------------
        l : float
            Regularizer for the nuclear norm.
        intial_tau : (num_treat,) float numpy array 
            Initial value(s) for tau.
        eps : float
            Convergence threshold.
        
        Returns
        -------------
        M : 2d float numpy array
            Estimated matrix.
        tau : (num_treat,) float numpy array
            Estimated treatment effects.
        """
        if initial_tau is None:
            tau = np.zeros(self.Z.shape[2])
        else:
            tau = initial_tau

        M, tau = self.als(tau, eps, l=l, method_non_neg=method_non_neg)
        return M, tau
    

    
    def non_convex_PR(self, r, initial_tau = None, eps = 1e-6, method_non_neg=None):
        """
        Non-Convex Panel Regression with the rank r

        Parameters
        -------------
        r : int rank constraint for the baseline matrix.
        intial_tau : (num_treat,) float numpy array 
            Initial value(s) for tau.
        eps : float
            Convergence threshold.
        
        Returns
        -------------
        M : 2d float numpy array
            Estimated baseline matrix.
        tau : (num_treat,) float numpy array
            Estimated treatment effects.
        """
        if initial_tau is None:
            tau = np.zeros(self.Z.shape[2])
        else:
            tau = initial_tau

        M, tau = self.als(tau, eps, r=r, method_non_neg=method_non_neg)
        return M, tau


    def DC_PR_with_suggested_rank(self, suggest_r = 1, method = 'non-convex', method_non_neg=None):
        """
            De-biased Convex Panel Regression with the suggested rank. Gradually decrease the nuclear-norm regularizer l until the rank of the next-iterated estimator exceeds r.
        
            :param O: observation matrix
            :param Z: intervention matrix
        
        """
        ## determine pre_tau
        pre_tau = self.solve_tau(self.O)

        if method == 'convex' or method == 'auto':
            ## determine l
            coef = 1.1
            _, s, _ = util.svd_fast(self.O-np.tensordot(self.Z, pre_tau,  axes=([2], [0])))
            l = s[1]*coef
            ##inital pre_M and pre_tau for current l
            pre_M, pre_tau = self.DC_PR_with_l(l, initial_tau = pre_tau, method_non_neg=method_non_neg)
            l = l / coef
            while (True):
                M, tau = self.DC_PR_with_l(l, initial_tau = pre_tau, method_non_neg=method_non_neg)
                if (np.linalg.matrix_rank(M) > suggest_r):
                    M_debias, tau_debias = self.debias(pre_M, pre_tau, l*coef)
                    if method_non_neg:
                        M = util.SVD_non_negative(M_debias, suggest_r)
                    else:
                        M = util.SVD(M_debias, suggest_r)
                    tau = tau_debias 
                    break
                pre_M = M
                pre_tau = tau
                l = l / coef
        if method == 'non-convex':
            M, tau = self.non_convex_PR(suggest_r, initial_tau = pre_tau, method_non_neg=method_non_neg)

        if method == 'auto':
            """
                select the best estimator from non-convex and convex
            """
            M1, tau1 = self.non_convex_PR(suggest_r, initial_tau = self.solve_tau(self.O), method_non_neg=method_non_neg)
            if np.linalg.matrix_rank(M) != suggest_r or np.linalg.norm(self.O-M-np.tensordot(self.Z, tau,  axes=([2], [0]))) > np.linalg.norm(self.O-M1-np.tensordot(self.Z, tau1,  axes=([2], [0]))):
                M = M1
                tau = tau1

        CI = self.panel_regression_CI(M, self.O-M-np.tensordot(self.Z, tau,  axes=([2], [0])))
        standard_deviation = np.sqrt(np.diag(CI))
        if len(tau) == 1:
            return M, tau[0], standard_deviation[0]
        else:
            return M, tau, standard_deviation


    def DC_PR_auto_rank(self, spectrum_cut = 0.002, method='convex', method_non_neg=None):
        s = np.linalg.svd(self.O, full_matrices = False, compute_uv=False)
        suggest_r = min(_gavish_donoho_rank(s, self.O.shape), _energy_rank(s, spectrum_cut))
        return self.DC_PR_with_suggested_rank(suggest_r = suggest_r, method=method, method_non_neg=method_non_neg)



    def panel_regression_CI(self, M, E):
        '''
        Compute the confidence interval of taus using the first-order approximation.
        
        Parameters:
        -------------
        M: the (approximate) baseline matrix
        E: the (approximate) noise matrix

        Returns
        -----------
        CI: a kxk matrix that charaterizes the asymptotic covariance matrix of treatment estimation from non-convex panel regression,
            where k is the number of treatments
        '''
        u, s, vh = util.svd_fast(M)
        r = np.sum(s / np.cumsum(s) >= 1e-6)
        u = u[:, :r]
        vh = vh[:r, :]

        X = np.zeros((self.Z.shape[0]*self.Z.shape[1], self.Z.shape[2]))
        for k in np.arange(self.Z.shape[2]):
            X[:, k] = util.remove_tangent_space_component(u, vh, self.Z[:, :, k]).reshape(-1)

        A = (np.linalg.inv(X.T@X)@X.T) 
        CI = (A * np.reshape(E**2, -1)) @ A.T
        return CI
    


# backward compatibility
def DC_PR_auto_rank(O, Z, spectrum_cut = 0.002, method='convex', method_non_neg=None):
    solver = DCPanelSolver(O, Z)
    res = solver.fit(spectrum_cut=spectrum_cut, method=method, method_non_neg=method_non_neg)
    return res.M, res.tau, res.std

def DC_PR_with_suggested_rank(O, Z, suggest_r = 1, method = 'convex', method_non_neg=None):
    solver = DCPanelSolver(O, Z)
    res = solver.fit(auto_rank=False, suggest_r=suggest_r, method=method, method_non_neg=method_non_neg)
    return res.M, res.tau, res.std