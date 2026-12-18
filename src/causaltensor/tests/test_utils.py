import numpy as np
import pandas as pd
import pytest

from causaltensor.utils import linalg
from causaltensor.utils.common import (
    extract_treatment_info_from_Z, get_fit_result_from_method,
    get_tau_from_method_with_error, treated_states_and_starts_from_Z,
)
from causaltensor.utils.panel import default_raw_datasets_path, prepare_panel


def test_linear_algebra():
    M = np.array([[3., -1., 0.], [0., 2., 1.]])
    for A in (M, M.T):
        u, s, vh = linalg.svd_fast(A)
        np.testing.assert_allclose((u * s) @ vh, A, atol=1e-10)
        assert np.linalg.matrix_rank(linalg.SVD(A, 1)) == 1
        np.testing.assert_allclose(linalg.SVD_soft(A, 0), A, atol=1e-10)
    assert np.all(linalg.non_negative_decomposition(M, r=1, method="svd") >= 0)
    assert np.all(linalg.non_negative_decomposition(M, l=0.5, method="svd") >= 0)
    N = linalg.nmf_decomposition(np.abs(M), r=1, random_state=1, l=0.01)
    assert N.shape == M.shape and np.all(N >= 0)
    u, _, vh = np.linalg.svd(M, full_matrices=False)
    projected = linalg.remove_tangent_space_component(u[:, :1], vh[:1], M)
    np.testing.assert_allclose(u[:, :1].T @ projected, 0, atol=1e-10)
    np.testing.assert_allclose(projected @ vh[:1].T, 0, atol=1e-10)
    with pytest.raises(ValueError):
        linalg.non_negative_decomposition(M, r=1, method="invalid")
    with pytest.raises(ValueError):
        linalg.non_negative_decomposition(M)


def test_dispatch_and_treatment_indices():
    O = np.arange(24, dtype=float).reshape(4, 6)
    Z = np.zeros_like(O)
    Z[1, 3:] = 1
    Z[3, 4:] = 1
    expected = ([1, 3], [3, 4])
    assert treated_states_and_starts_from_Z(Z) == expected
    assert extract_treatment_info_from_Z(pd.DataFrame(O), pd.DataFrame(Z)) == expected
    assert extract_treatment_info_from_Z(pd.DataFrame(O), None) == ([], [])
    result, error = get_fit_result_from_method("TC_BASELINE", O, Z)
    tau, error2 = get_tau_from_method_with_error("TC_BASELINE", O, Z)
    assert error is error2 is None and tau == pytest.approx(result.tau)
    result, error = get_fit_result_from_method("unknown", O, Z)
    tau, error2 = get_tau_from_method_with_error("unknown", O, Z)
    assert result is None and "Unknown method" in error
    assert np.isnan(tau) and "Unknown method" in error2

    O = pd.DataFrame([[1, 2]])
    assert extract_treatment_info_from_Z(O, pd.DataFrame([[0, 0]])) == ([], [])
    assert treated_states_and_starts_from_Z(np.zeros((1, 2))) == ([], [])


def test_prepare_panel():
    Y = pd.DataFrame([[1, 2], [3, 4]], index=["a", "b"], columns=[1, 2])
    Z = pd.DataFrame([[2]], index=["b"], columns=[2])
    O, mask = prepare_panel(Y, Z)
    np.testing.assert_array_equal(O, Y.values)
    np.testing.assert_array_equal(mask, [[0, 0], [0, 1]])
    assert prepare_panel(Y, None)[1] is None
    assert default_raw_datasets_path().endswith("/")


def test_public_method_dispatch():
    from causaltensor.utils.common import CANONICAL_ESTIMATOR_METHODS
    rng = np.random.default_rng(7)
    Z = np.zeros((12, 18))
    Z[:3, 10:] = 1
    O = rng.normal(size=Z.shape) + 2 * Z
    for method in CANONICAL_ESTIMATOR_METHODS:
        result, error = get_fit_result_from_method(method, O, Z)
        assert error is None, (method, error)
        assert result.baseline.shape == O.shape
        assert np.isfinite(result.tau).all()




def test_dataset_loader_conversions():
    from causaltensor.datasets.dataset_loader import _day_to_period, create_y_dataframe, create_z_dataframe
    days = pd.Series([0, 6, 7, 30])
    np.testing.assert_array_equal(_day_to_period(days, "W"), [0, 0, 1, 4])
    np.testing.assert_array_equal(_day_to_period(days, "M"), [0, 0, 0, 1])
    np.testing.assert_array_equal(_day_to_period(days, "D"), days)
    with pytest.raises(ValueError):
        _day_to_period(days, "invalid")
    data = pd.DataFrame({"unit": ["a", "a", "b", "b", "c", "c"],
                         "time": [1, 2, 1, 2, 1, 2], "value": [1., 2., 3., 4., np.nan, 6.]})
    Y = create_y_dataframe(data, "unit", "time", "value")
    assert list(Y.index) == ["a", "b"]
    Z = create_z_dataframe(Y, "a", 2)
    np.testing.assert_array_equal(Z.to_numpy(), [[0, 1], [0, 0]])


def test_large_aspect_ratio_projection():
    rng = np.random.default_rng(5)
    for shape in ((10001, 2), (2, 10001)):
        Z = rng.normal(size=shape)
        u, _, vh = np.linalg.svd(Z, full_matrices=False)
        P = linalg.remove_tangent_space_component(u[:, :1], vh[:1], Z)
        np.testing.assert_allclose(u[:, :1].T @ P, 0, atol=1e-10)
        np.testing.assert_allclose(P @ vh[:1].T, 0, atol=1e-10)
    assert np.isfinite(linalg.nmf_decomposition(np.abs(Z), r=1, random_state=0)).all()
