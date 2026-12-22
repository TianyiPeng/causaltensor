import numpy as np
import pandas as pd
import pytest

from causaltensor.semi_synthetic import (
    empirical_critical_abs_tau, run_aa_test, run_cate, run_empirical_power_grid,
    run_experiment,
)
from causaltensor.semi_synthetic.utils import build_baseline_M, inject_treatment_centered


@pytest.fixture(scope="module")
def observed_panel():
    rng = np.random.default_rng(9)
    O = 10 + rng.normal(size=(24, 2)) @ rng.normal(size=(2, 24))
    Z = np.zeros_like(O)
    Z[-1, 12:] = 1
    O += 3 * Z
    return O, Z


def test_experiment(observed_panel):
    O, Z = observed_panel
    for baseline_type in ("control", "pre-treatment"):
        M, n, t = build_baseline_M(O, [23], [12], baseline_type)
        expected = O[:-1] if baseline_type == "control" else O[:, :12]
        np.testing.assert_array_equal(M, expected)
        assert (n, t) == expected.shape
        for dependent in (False, True):
            simulated, tau = inject_treatment_centered(
                M, np.ones_like(M), treatment_level=-0.2, baseline_dependent=dependent, rng=3
            )
            assert np.mean(simulated - M) == pytest.approx(tau)
            assert tau == pytest.approx(-0.2 * np.mean(np.abs(M)))

        kwargs = dict(methods=["OLS_DID"], patterns=["Block", "Staggered"],
                      treatment_levels=[0.1, 0.2], n_trials=2, seed=4,
                      baseline_type=baseline_type, verbose=False)
        df = run_experiment(O, Z, **kwargs)
        assert len(df) == 8
        assert np.isfinite(df[["tau_star", "tau_hat", "error"]]).all().all()
        np.testing.assert_allclose(df.error, abs(df.tau_star - df.tau_hat) / abs(df.tau_star))
        pd.testing.assert_frame_equal(df, run_experiment(O, Z, **kwargs))
    filtered = run_experiment(
        O, Z, methods={"OLS_DID": ["IID", "Block"]},
        patterns=["IID", "Block", "Staggered", "Adaptive"], n_trials=1, verbose=False,
    )
    assert set(filtered.pattern) == {"IID", "Block"}
    assert np.isfinite(filtered.tau_hat).all()
    with pytest.raises(ValueError, match="same shape"):
        run_experiment(O, Z[:, :-1], verbose=False)
    with pytest.raises(ValueError, match="Unknown pattern"):
        run_experiment(O, Z, patterns=["unknown"], verbose=False)


def test_aa_and_power(observed_panel):
    O, Z = observed_panel
    null = run_aa_test(O, Z, methods=["OLS_DID"], patterns=["Block"],
                       n_trials=6, seed=2, verbose=False)
    assert len(null) == 6 and np.isfinite(null.tau_hat).all()
    thresholds = empirical_critical_abs_tau(null, alpha=0.1)
    assert thresholds.n_null.iloc[0] == 6
    assert thresholds.critical_abs_tau.iloc[0] == pytest.approx(np.quantile(abs(null.tau_hat), 0.9))
    extra = run_aa_test(O, Z, methods=["OLS_DID"], patterns=["Staggered", "Adaptive"],
                        baseline_type="pre-treatment", n_trials=2, seed=3, verbose=False)
    assert len(extra) == 4 and np.isfinite(extra.tau_hat).all()
    printed = run_aa_test(O, Z, methods=["OLS_DID"], patterns=["Block"],
                          n_trials=2, seed=3, verbose=True)
    assert len(printed) == 2
    cutoffs, power = run_empirical_power_grid(
        O, Z, null, [0, 0.5], methods=["OLS_DID"], patterns=["Block"],
        alpha=0.1, n_trials_per_effect=5, seed=3,
    )
    pd.testing.assert_frame_equal(cutoffs, thresholds)
    assert len(power) == 2 and (power.n_trials == 5).all()
    assert power.power.between(0, 1).all()
    assert (power.ci_low <= power.power).all() and (power.power <= power.ci_high).all()


def test_cate(observed_panel):
    O, Z = observed_panel
    X = np.random.default_rng(2).normal(size=(len(O), 2))
    metrics, gates = run_cate(O, Z, X, covariate_names=["a", "b"], betas=[1, -1],
                              methods=["OLS_DID"], n_trials=2, verbose=False)
    assert len(metrics) == 2 and np.isfinite(metrics.root_pehe).all()
    assert set(gates.covariate) == {"a", "b"}
    assert set(gates.group) == {"Low", "High"}
    with pytest.raises(ValueError, match="covariates"):
        run_cate(O, Z, X[:-1], covariate_names=["a", "b"], betas=[1, -1])


def test_verbose_experiment_and_failed_method(observed_panel, capsys):
    O, Z = observed_panel
    df = run_experiment(O, Z, methods=["OLS_DID", "unknown"], patterns=["Block"],
                        treatment_levels=[0, 0.2], n_trials=2, verbose=True)
    assert df.loc[df.method == "unknown", "tau_hat"].isna().all()
    assert df.loc[df.treatment_level == 0, "error"].isna().all()
    assert "Summary" in capsys.readouterr().out


def test_null_calibration_edge_cases(observed_panel):
    from causaltensor.semi_synthetic.aa_test import draw_synthetic_z
    from causaltensor.semi_synthetic.empirical_power import _wilson_interval
    O, Z = observed_panel
    with pytest.raises(ValueError, match="Unknown pattern"):
        draw_synthetic_z(O, "unknown", np.random.default_rng(0))
    with pytest.raises(ValueError, match="alpha"):
        empirical_critical_abs_tau(pd.DataFrame(), alpha=0)
    null = pd.DataFrame({"method": ["OLS_DID"] * 3, "pattern": ["Block"] * 3,
                         "tau_hat": [1., np.nan, np.inf]})
    critical = empirical_critical_abs_tau(null)
    assert critical.n_null.iloc[0] == 1 and np.isnan(critical.critical_abs_tau.iloc[0])
    assert np.isnan(_wilson_interval(0, 0)).all()
    _, power = run_empirical_power_grid(O, Z, null, [0.1], methods=["OLS_DID"],
                                         patterns=["Block"], n_trials_per_effect=1)
    assert power.n_trials.iloc[0] == 0 and np.isnan(power.power.iloc[0])


def test_default_experiment_respects_patterns(observed_panel, monkeypatch):
    import importlib
    experiment = importlib.import_module("causaltensor.semi_synthetic.experiment")
    monkeypatch.setattr(experiment, "get_tau_from_method", lambda *args: 1.0)
    O, Z = observed_panel
    df = run_experiment(O, Z, patterns=["Block"], n_trials=1, verbose=False)
    assert set(df.pattern) == {"Block"}
    assert "OLS_DID" in set(df.method)
