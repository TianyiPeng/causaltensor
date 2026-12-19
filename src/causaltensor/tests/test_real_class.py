import numpy as np
import pytest

from causaltensor.real import estimate


def test_real_estimation():
    rng = np.random.default_rng(8)
    Z = np.zeros((12, 16))
    Z[:3, 9:] = 1
    O = rng.normal(size=(12, 1)) + rng.normal(size=(1, 16)) + 2 * Z
    O += rng.normal(scale=0.05, size=Z.shape)
    single = estimate(O, Z, "OLS_DID", verbose=False)
    assert single == pytest.approx(2, abs=0.1)
    results = estimate(O, Z, ["OLS_DID", "SDID", "OLS_DID"], verbose=False)
    assert list(results) == ["OLS_DID", "SDID"]
    assert results["OLS_DID"] == pytest.approx(single)
    assert results["SDID"] == pytest.approx(2, abs=0.2)
    with pytest.raises(ValueError, match="same shape"):
        estimate(O, Z[:, :-1], "OLS_DID", verbose=False)
    with pytest.raises(ValueError, match="Unknown method"):
        estimate(O, Z, "unknown", verbose=False)


def test_verbose_failure(monkeypatch, capsys):
    import importlib
    module = importlib.import_module("causaltensor.real.estimate")
    monkeypatch.setattr(module, "get_tau_from_method_with_error", lambda *args: (None, "fit failed"))
    result = estimate(np.ones((2, 3)), np.zeros((2, 3)), "OLS_DID", verbose=True)
    assert np.isnan(result)
    assert "FAILED (fit failed)" in capsys.readouterr().out


def test_public_fit_and_inference():
    from causaltensor.real import fit
    rng = np.random.default_rng(21)
    X = rng.normal(size=(12, 10, 1))
    Z = np.zeros((12, 10))
    Z[:4, 6:] = 1
    O = rng.normal(size=Z.shape) + 1.5 * X[:, :, 0] + 2 * Z
    result = fit(O, Z, "OLS_DID", X=X)
    assert result.inference_method == "unit-clustered CR0"
    assert estimate(O, Z, "OLS_DID", X=X, verbose=False) == pytest.approx(float(result.tau))
    low, high = result.normal_ci()
    assert np.all(low < result.tau) and np.all(high > result.tau)
    assert np.all((result.normal_pvalue() >= 0) & (result.normal_pvalue() <= 1))
    with pytest.raises(ValueError, match="level"):
        result.normal_ci(1)
    adjusted = fit(O, Z, "DCPR", X=X, suggest_r=1, method="non-convex")
    assert adjusted.std_tau is None
    assert adjusted.normal_ci() is adjusted.normal_pvalue() is None
    from causaltensor.cauest import CovariancePCAPanelSolver
    omega = np.ones_like(Z)
    omega[0, 1] = 0
    pca = CovariancePCAPanelSolver(O, Z, X=X, Omega=omega, suggest_r=1)
    boot = pca.fit(bootstrap=2, random_state=4)
    assert np.isfinite(boot.std_tau) and boot.inference_method == "unit bootstrap"
    with pytest.raises(ValueError, match="covariates"):
        fit(O, Z, "TC_BASELINE", X=X)


def test_normal_inference_zero_standard_error():
    from causaltensor.cauest.result import Result
    result = Result(tau=np.array([0., 2.]), std_tau=np.zeros(2))
    np.testing.assert_array_equal(result.normal_pvalue(), [1., 0.])
    low, high = result.normal_ci()
    np.testing.assert_array_equal(low, high)


def test_fit_routes_covariates_and_options():
    from causaltensor.real import fit
    rng = np.random.default_rng(13)
    X = rng.normal(size=(10, 10, 1))
    Z = np.zeros((10, 10))
    Z[:3, 6:] = 1
    O = rng.normal(size=Z.shape) + X[:, :, 0] + 2 * Z
    for method, covariates, options in (
        ("DCPR", X, dict(suggest_r=1, method="non-convex")),
        ("MC_NNM_CV", X, dict(cross_validation=False, list_l=[1.], bootstrap=2, random_state=4)),
        ("CovPCA", X, dict(suggest_r=1, bootstrap=2, random_state=4)),
        ("SDID", X, {}),
        ("SC", X[:, 0, :], dict(pval=True)),
        ("RSC", X, dict(suggest_r=1, pval=True)),
    ):
        result = fit(O, Z, method, X=covariates, **options)
        assert result.baseline.shape == O.shape and np.isfinite(result.tau).all(), method
        if method in ("SC", "RSC"):
            assert result.inference_method == "unit placebo p-values (approximate)"
            assert result.normal_pvalue() is None
        if method == "MC_NNM_CV":
            assert np.isfinite(result.std_tau)


def test_summary_normal_inference(capsys):
    from causaltensor.cauest.result import Result

    Result(tau=2., std_tau=0.5).summary()
    output = capsys.readouterr().out
    assert "95% normal CI" in output
    assert "Normal p-value (tau=0)" in output
    Result(tau=2.).summary()
    assert "95% normal CI" not in capsys.readouterr().out
