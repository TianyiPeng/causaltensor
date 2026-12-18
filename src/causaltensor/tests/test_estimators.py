import numpy as np
import pytest

from causaltensor.cauest import (
    DIDPanelSolver, SDIDPanelSolver, DCPanelSolver, MCNNMPanelSolver,
    CovariancePCAPanelSolver, OLSSCPanelSolver, RSCPanelSolver,
)
from causaltensor.synthetic.utils import add_noise, generate_low_rank_M
from causaltensor.utils.treatment_patterns import Z_iid


SOLVERS = [
    DIDPanelSolver, SDIDPanelSolver, DCPanelSolver, MCNNMPanelSolver,
    CovariancePCAPanelSolver, OLSSCPanelSolver, RSCPanelSolver,
]


def _panel():
    rng = np.random.default_rng(12)
    n, t = 12, 30
    X = rng.normal(size=(n, 2))
    baseline = rng.normal(size=(n, 2)) @ rng.normal(size=(2, t))
    baseline += rng.normal(scale=0.1, size=(n, t))
    Z = np.zeros((n, t))
    Z[-1, 19:] = 1
    return baseline, Z, X


def _check_known_effect(solver):
    rng = np.random.default_rng(33)
    factors = rng.normal(size=(20, 2))
    factors[-4:] = factors[:8].mean(axis=0)
    baseline = factors @ rng.normal(size=(2, 24))
    if solver is DIDPanelSolver:
        baseline = rng.normal(size=(20, 1)) + rng.normal(size=(1, 24))
    Z = np.zeros_like(baseline)
    Z[-4:, 14:] = 1
    options, fit = {}, {}
    if solver is DCPanelSolver:
        options['suggest_r'] = 2
        fit['method'] = 'non-convex'
    elif solver is CovariancePCAPanelSolver:
        options.update(suggest_r=2, fixed_effects='none')
    elif solver is RSCPanelSolver:
        options['suggest_r'] = 2
    elif solver is MCNNMPanelSolver:
        fit.update(cross_validation=False, list_l=[0.001])
    result = solver(baseline + 2 * Z, Z, **options).fit(**fit)
    assert result.tau == pytest.approx(2, abs=0.02)


def _check_results(solver, baseline, Z, X):
    O = baseline + 5 * Z
    time_x = ((X[:, :1] - X[:, :1].mean()) / X[:, :1].std())[:, None, :]
    time_x = time_x * np.linspace(-1, 1, O.shape[1])[None, :, None]
    for covariates in (None, X[:, :1] if solver is OLSSCPanelSolver else time_x):
        options = {'pval': True} if solver is OLSSCPanelSolver else {}
        model = solver(O, Z, X=covariates, **options)
        result = model.fit(pval=True) if solver is RSCPanelSolver else model.fit()
        assert result.baseline.shape == O.shape
        assert np.isfinite(result.baseline).all()
        assert np.isfinite(result.tau).all()
        np.testing.assert_allclose(result.effect_matrix, (O - result.baseline) * Z)
        assert result.z_pattern == 'block'
        assert np.isfinite(result.untreated_rmse)
        assert np.isfinite(result.control_rmse)
        assert np.isfinite(result.treated_pre_exposure_rmse)
        assert result.summary() is result
        if solver is DIDPanelSolver and covariates is None:
            fig = result.plot_actual_vs_counterfactual(unit=len(O) - 1)
            np.testing.assert_allclose(fig.data[0].y, O[-1])
            np.testing.assert_allclose(fig.data[1].y, result.baseline[-1])
        if solver is DIDPanelSolver or (solver is DCPanelSolver and covariates is None):
            assert np.isfinite(result.std_tau).all()
        if solver is DCPanelSolver and covariates is not None:
            assert result.std_tau is None
        if solver in (OLSSCPanelSolver, RSCPanelSolver):
            assert len(result.individual_te) == 1
            assert 0 < result.individual_te[0][2] <= 1
    return time_x


def _check_options(solver, baseline, Z, X, time_x):
    O = baseline + 5 * Z
    if solver in (DIDPanelSolver, MCNNMPanelSolver, CovariancePCAPanelSolver):
        omega = np.ones_like(O)
        omega[0, 3] = omega[1, 6] = 0
        fit = {'cross_validation': False, 'list_l': [1.0]} if solver is MCNNMPanelSolver else {}
        a = solver(O, Z, Omega=omega).fit(**fit)
        b = solver(O + 1000 * (1 - omega), Z, Omega=omega).fit(**fit)
        np.testing.assert_allclose(a.tau, b.tau)
        np.testing.assert_allclose(a.baseline, b.baseline)
    if solver in (SDIDPanelSolver, MCNNMPanelSolver, CovariancePCAPanelSolver):
        new_Z = np.zeros_like(Z)
        new_Z[:3, 19:] = 1
        fit = {'cross_validation': False, 'list_l': [1.0]} if solver is MCNNMPanelSolver else {}
        result = solver(baseline + 5 * new_Z, new_Z, X=time_x).fit(
            bootstrap=5, random_state=42, **fit
        )
        assert np.isfinite(result.std_tau) and result.std_tau >= 0
        assert result.std_tau ** 2 == pytest.approx(result.covariance_tau)
        assert result.inference_method == 'unit bootstrap'
    if solver is SDIDPanelSolver:
        new_Z = np.zeros_like(Z)
        new_Z[:3, 17:] = 1
        new_Z[3:6, 21:] = 1
        result = solver(baseline + 5 * new_Z, new_Z).fit()
        assert result.z_pattern == 'staggered'
        assert len(result.cohort_effects) == 2
        assert np.isfinite(result.tau)
    if solver is DCPanelSolver:
        result = solver(O, Z, suggest_r=2).fit(method='non-convex')
        assert np.isfinite(result.tau)
        assert np.linalg.matrix_rank(result.M) <= 4
    if solver is CovariancePCAPanelSolver:
        result = solver(O, Z, suggest_r=2, fixed_effects='none').fit()
        assert np.isfinite(result.tau)
        assert np.linalg.matrix_rank(result.M) == 2
    if solver is CovariancePCAPanelSolver:
        result = solver(O, Z, rank_selection='cv', cv_folds=2, seed=7).fit()
        assert np.isfinite(result.tau)
    if solver is MCNNMPanelSolver:
        omega = np.ones_like(O)
        omega[0, 3] = omega[1, 6] = 0
        result = solver(O, Z, Omega=omega).fit(cross_validation=True, K=2, list_l=[0.5, 1.0])
        assert np.isfinite(result.tau)
        result = solver(O, Z).fit(cross_validation=True)
        assert np.isfinite(result.tau)


@pytest.mark.parametrize('solver', SOLVERS, ids=lambda solver: solver.__name__)
def test_estimator(solver):
    baseline, Z, X = _panel()
    time_x = _check_results(solver, baseline, Z, X)
    _check_known_effect(solver)
    _check_options(solver, baseline, Z, X, time_x)
    if solver is DCPanelSolver:
        rng = np.random.default_rng(42)
        M = generate_low_rank_M(50, 60, rank=3, mean=2, rng=rng)
        Z1, Z2 = (Z_iid(M, p_treat=0.2, rng=rng) for _ in range(2))
        O = M + Z1 - 0.5 * Z2 + add_noise(M, noise_scale=0.1, rng=rng)
        result = solver(O, [Z1, Z2], suggest_r=3).fit(method='non-convex')
        np.testing.assert_allclose(result.tau, [1, -0.5], atol=0.15)

    if solver is MCNNMPanelSolver:
        from causaltensor.cauest.MCNNM import _make_mcnnm_cv_fold_masks, _mcnnm_cv_fold_ok
        rng = np.random.default_rng(5)
        Z = np.zeros((8, 12))
        Z[:2, 8:] = 1
        omega = np.ones_like(Z)
        omega[3, 4] = 0
        train, valid = _make_mcnnm_cv_fold_masks(omega, Z, 0.7, rng)
        assert _mcnnm_cv_fold_ok(train, valid, Z)
        assert not np.any(train & valid)
        np.testing.assert_array_equal(train | valid, omega)
        O = rng.normal(size=Z.shape) + 2 * Z
        with pytest.raises(ValueError, match="only consist"):
            MCNNMPanelSolver(O, Z + 2)
        with pytest.raises(ValueError, match="whole row"):
            MCNNMPanelSolver(O, np.ones_like(Z))
        with pytest.raises(ValueError, match="list_l"):
            MCNNMPanelSolver(O, Z).fit(cross_validation=False)
        with pytest.raises(ValueError, match="Bootstrap"):
            MCNNMPanelSolver(O, Z).fit(cross_validation=False, list_l=[1.], bootstrap=1)
        result = MCNNMPanelSolver(O, Z, Omega=omega).fit(K=2)
        assert np.isfinite(result.tau)
        # Suggested rank follows a different regularization path from CV.
        O_rank = np.random.default_rng(4).normal(size=(6, 8))
        Z_rank = np.zeros_like(O_rank)
        Z_rank[:2, 5:] = 1
        result = MCNNMPanelSolver(O_rank, Z_rank).solve_with_suggested_rank(O_rank, suggest_r=1)
        assert np.linalg.matrix_rank(result.M) <= 1
        assert np.isfinite(result.tau)


    if solver is SDIDPanelSolver:
        for outcomes, mask, covariates, message in (
            (None, Z, None, "provided"),
            (baseline[:, :, None], Z, None, "shape"),
            (baseline, Z[:, :-1], None, "same shape"),
            (baseline, Z + 2, None, "0/1"),
            (baseline, Z, X, "X must have shape"),
        ):
            with pytest.raises(ValueError, match=message):
                SDIDPanelSolver(outcomes, mask, X=covariates)
    if solver is CovariancePCAPanelSolver:
        from causaltensor.cauest.CovariancePCA import covariance_PCA
        O = baseline + 5 * Z
        for mask, options, message in (
            (Z[:, :-1], {}, "same shape"),
            (np.zeros_like(Z), {}, "treated entry"),
            (Z, {"Omega": np.zeros_like(Z)}, "No control"),
            (Z, {"fixed_effects": "invalid"}, "fixed_effects"),
            (Z, {"rank_selection": "invalid"}, "rank_selection"),
            (Z, {"spectrum_cut": 0}, "spectrum_cut"),
            (Z, {"rank_selection": "cv", "cv_folds": 0}, "cv_folds"),
            (Z, {"rank_selection": "cv", "rank_penalty_lambda": -1}, "rank_penalty"),
            (Z, {"suggest_r": 100}, "suggest_r"),
        ):
            with pytest.raises(ValueError, match=message):
                covariance_PCA(O, mask, **options)
    if solver is OLSSCPanelSolver:
        import cvxpy as cp
        from unittest.mock import patch
        from causaltensor.cauest.OLSSyntheticControl import _solve_simplex_qp

        solve = cp.Problem.solve

        def without_clarabel(problem, *args, **kwargs):
            if kwargs.get("solver") == cp.CLARABEL:
                raise cp.SolverError("unavailable")
            return solve(problem, *args, **kwargs)

        with patch.object(cp.Problem, "solve", without_clarabel):
            weights = _solve_simplex_qp(np.eye(3), np.array([0.2, 0.3, 0.5]))
        np.testing.assert_allclose(weights, [0.2, 0.3, 0.5], atol=1e-4)
    if solver is RSCPanelSolver:
        from causaltensor.cauest.RobustSyntheticControl import stagger_pattern_RSC, robust_synthetic_control
        rng = np.random.default_rng(8)
        O = rng.normal(size=(10, 2)) @ rng.normal(size=(2, 16))
        Z = np.zeros_like(O)
        Z[0, 8:] = 1
        Z[1, 11:] = 1
        O += 2 * Z
        for fn in (stagger_pattern_RSC, robust_synthetic_control):
            M, tau = fn(O, Z, suggest_r=2)
            assert M.shape == O.shape
            assert tau == pytest.approx(2, abs=1e-8)
            with pytest.raises(ValueError):
                fn(O, Z, suggest_r=100)



def test_contemporaneous_baseline():
    from causaltensor.cauest import TCBaselinePanelSolver
    O = np.array([[1., 2., 3.], [3., 4., 5.], [7., 8., 9.]])
    Z = np.array([[0, 0, 0], [0, 1, 0], [1, 1, 0]])
    result = TCBaselinePanelSolver(O, Z).fit()
    np.testing.assert_allclose(result.baseline, [[2, 2, 17/3]] * 3)
    assert result.tau == pytest.approx((5 + 2 + 6) / 3)
    for invalid in (np.zeros_like(Z), Z + 2, np.ones_like(Z)):
        with pytest.raises(ValueError):
            TCBaselinePanelSolver(O, invalid).fit()
    with pytest.raises(ValueError):
        result.plot_actual_vs_counterfactual(unit=99)




def test_result_diagnostics():
    from causaltensor.cauest.result import Result
    O = np.array([[1., 2., 4.], [2., 3., 5.]])
    M = np.array([[1., 2., 3.], [1., 2., 3.]])
    Z = np.array([[0, 0, 1], [0, 0, 0]])
    result = Result(baseline=M, tau=1)
    assert result.untreated_rmse is None
    result.O, result.Z = O, Z
    assert result.z_pattern == "block"
    assert result.untreated_rmse == pytest.approx(np.sqrt(np.mean((O - M)[Z == 0] ** 2)))
    assert result.control_rmse == pytest.approx(np.sqrt(2))
    assert result.treated_pre_exposure_rmse == 0
    assert result.rmspe_ratio is None
    assert np.isfinite(result.untreated_r2)
    assert result.pre_exposure_rmse == pytest.approx(np.sqrt(6 / 5))
    with pytest.raises(ValueError, match="O and baseline"):
        Result(tau=1).plot_actual_vs_counterfactual(0)
    missing_z = Result(baseline=M, tau=1)
    missing_z.O = O
    with pytest.raises(ValueError, match="Z"):
        missing_z.plot_actual_vs_counterfactual(0)
    Result(tau=np.array([1., 2.]), std_tau=np.array([0.1, 0.2])).summary()
    Z[0] = [0, 1, 0]
    assert result.z_pattern == "non-monotone"
    Z[:] = 0
    assert result.z_pattern is None and result.treated_pre_exposure_rmse is None

    from causaltensor.cauest.result import Result
    O = np.arange(24, dtype=float).reshape(4, 6)
    Z = np.zeros_like(O)
    Z[0, 2:] = 1
    Z[1, 4:] = 1
    result = Result(baseline=O - 1, tau=1)
    result.O, result.Z = O, Z
    assert result.z_pattern == "staggered"
    for unit in (0, 3):
        fig = result.plot_actual_vs_counterfactual(unit, time_labels=list("abcdef"))
        assert len(fig.data) >= 2
    Z[0, 4] = 0
    assert result.z_pattern == "non-monotone"
    assert len(result.plot_actual_vs_counterfactual(0).data) >= 2


def test_soft_imputation():
    from causaltensor.cauest.MCNNM import soft_impute
    O = np.array([[3., 2., 1.], [2., 1., 0.]])
    omega = np.ones_like(O)
    np.testing.assert_allclose(soft_impute(O, omega, 0), O, atol=1e-10)
    omega[0, 2] = 0
    changed = O.copy()
    changed[0, 2] = 1000
    M = soft_impute(O, omega, 0.5)
    np.testing.assert_allclose(M, soft_impute(changed, omega, 0.5))
    assert np.isfinite(M).all()

def test_result_empty_diagnostics():
    from causaltensor.cauest.result import Result
    result = Result(baseline=np.ones((2, 3)), tau=0)
    result.O = np.ones((2, 3))
    result.Z = np.array([[1, 1, 1], [0, 0, 0]])
    assert result.untreated_r2 is None
    assert result.treated_pre_exposure_rmse is None
    assert result.rmspe_ratio is None
    result.Z[:] = 1
    assert result.untreated_rmse is None and result.control_rmse is None


def test_dcpr_nonnegative_rank_step():
    rng = np.random.default_rng(11)
    O = rng.uniform(1, 3, size=(8, 10))
    Z = np.zeros_like(O)
    Z[:2, 6:] = 1
    solver = DCPanelSolver(O, Z)
    M, tau = solver.als(np.zeros(1), eps=0.01, r=1, method_non_neg="svd")
    assert M.shape == O.shape and np.all(M >= 0)
    assert np.isfinite(tau).all()


def test_covpca_rank_and_bootstrap_validation():
    rng = np.random.default_rng(6)
    O = rng.normal(size=(8, 12))
    Z = np.zeros_like(O)
    Z[0, 7:] = 1
    for options in (
        {"suggest_r": 100}, {"rank_selection": "invalid"}, {"spectrum_cut": 0},
        {"rank_selection": "cv", "cv_folds": 0},
        {"rank_selection": "cv", "rank_penalty_lambda": -1},
    ):
        with pytest.raises(ValueError):
            CovariancePCAPanelSolver(O, Z, **options).fit()
    with pytest.raises(ValueError, match="Bootstrap"):
        CovariancePCAPanelSolver(O, Z).fit(bootstrap=3)


def test_sdid_rescaling_fallback(monkeypatch):
    O = np.arange(12, dtype=float).reshape(3, 4)
    calls = []
    def solve(X, Z, treated, donors, start):
        calls.append(X.copy())
        if len(calls) == 1:
            return None, None, False, None, None
        return 2., np.ones_like(X), True, np.ones(3), np.ones(4)
    monkeypatch.setattr(SDIDPanelSolver, "_solve_all_steps", staticmethod(solve))
    tau, baseline, _, _ = SDIDPanelSolver._solve_with_rescaling(O, O, [0], [1, 2], 2)
    scale = O.std()
    np.testing.assert_allclose(calls[1], O / scale)
    assert tau == pytest.approx(2 * scale)
    np.testing.assert_allclose(baseline, scale)


def test_mcnnm_cv_mask_repair():
    from causaltensor.cauest.MCNNM import _make_mcnnm_cv_fold_masks, _mcnnm_cv_fold_ok
    observed = np.ones((4, 4), dtype=bool)
    for treated in (False, True):
        Z = np.zeros_like(observed)
        if treated:
            Z[0, 3] = True
        train, valid = _make_mcnnm_cv_fold_masks(observed, Z, 1, np.random.default_rng(0))
        assert _mcnnm_cv_fold_ok(train, valid, Z)
        assert not np.any(train & valid)
        np.testing.assert_array_equal(train | valid, observed)
        if treated:
            assert valid[0, 3]
    Z = np.zeros_like(observed)
    train, valid = _make_mcnnm_cv_fold_masks(observed, Z, 0, np.random.default_rng(4))
    assert _mcnnm_cv_fold_ok(train, valid, Z)
    with pytest.raises(ValueError, match="cross-validation"):
        _make_mcnnm_cv_fold_masks(observed, Z, 0.5, np.random.default_rng(0), max_attempts=0)
    assert not _mcnnm_cv_fold_ok(train, np.zeros_like(valid), Z)


def test_result_summary_patterns(capsys):
    from causaltensor.cauest.result import Result
    O = np.arange(12, dtype=float).reshape(3, 4)
    result = Result(baseline=O - 0.5, tau=np.array([1., 2.]), std_tau=0.2, inference_method="bootstrap")
    result.O = O
    for Z, label in (
        (np.array([[0, 0, 1, 1], [0, 1, 1, 1], [0, 0, 0, 0]]), "Staggered"),
        (np.array([[0, 1, 0, 1], [0, 1, 0, 1], [1, 0, 1, 0]]), "Non-monotone"),
        (np.ones((3, 4)), "N/A"),
    ):
        result.Z = Z
        assert result.summary() is result
        output = capsys.readouterr().out
        assert label in output and "bootstrap" in output
    with pytest.raises(ValueError, match="baseline"):
        Result().plot_actual_vs_counterfactual(0)
    result.Z = None
    with pytest.raises(ValueError, match="Z"):
        result.plot_actual_vs_counterfactual(0)


def test_covpca_no_fixed_effects_with_covariates_and_bootstrap():
    rng = np.random.default_rng(41)
    X = rng.normal(size=(10, 8, 1))
    Z = np.zeros((10, 8))
    Z[:4, 5:] = 1
    O = 1.7 * X[:, :, 0] + rng.normal(size=Z.shape) + 2 * Z
    result = CovariancePCAPanelSolver(O, Z, X=X, fixed_effects="none", suggest_r=1).fit(
        bootstrap=3, random_state=8
    )
    assert result.baseline.shape == O.shape
    assert np.isfinite(result.std_tau) and result.inference_method == "unit bootstrap"


def test_sdid_invalid_panels_and_failed_rescaling(monkeypatch):
    O = np.arange(24.).reshape(4, 6)
    Z = np.zeros_like(O)
    with pytest.raises(ValueError, match="treated unit"):
        SDIDPanelSolver(O, Z)
    with pytest.raises(ValueError, match="donor"):
        SDIDPanelSolver(O, np.ones_like(O))
    Z[0, 1:] = 1
    with pytest.raises(ValueError, match="pre-treatment"):
        SDIDPanelSolver(O, Z)
    Z[0] = [0, 0, 1, 0, 1, 1]
    with pytest.raises(ValueError, match="monotone"):
        SDIDPanelSolver(O, Z)
    Z[0] = [0, 0, 1, 1, 1, 1]
    with pytest.raises(ValueError, match="X must"):
        SDIDPanelSolver(O, Z, X=np.ones(O.shape))
    with pytest.raises(ValueError, match="Bootstrap"):
        SDIDPanelSolver(O, Z).fit(bootstrap=2)
    with pytest.raises(ValueError, match="cohort"):
        SDIDPanelSolver._solve_all_steps(O, Z, [0], [1], 1)
    calls = []
    def fail(X, Z, treated, donors, start):
        calls.append(X.copy())
        return None, None, False, None, None
    monkeypatch.setattr(SDIDPanelSolver, "_solve_all_steps", staticmethod(fail))
    with pytest.raises(RuntimeError, match="rescaling"):
        SDIDPanelSolver._solve_with_rescaling(np.zeros_like(O), Z, [0], [1], 2)
    assert len(calls) == 2 and np.isfinite(calls[1]).all()


def test_sdid_cohort_summary():
    rng = np.random.default_rng(17)
    O = rng.normal(size=(8, 10))
    Z = np.zeros_like(O)
    Z[:2, 4:] = 1
    Z[2:4, 6:] = 1
    result = SDIDPanelSolver(O + 2 * Z, Z).fit(bootstrap=2, random_state=11)
    weights = result.cohort_weights
    assert result.tau == pytest.approx(sum(weights[k] * v for k, v in result.cohort_effects.items()) / sum(weights.values()))
    assert np.isfinite(result.std_tau)
    assert result.summary() is result
