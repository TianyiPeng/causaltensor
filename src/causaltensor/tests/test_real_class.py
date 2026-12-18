import numpy as np
import pytest

from causaltensor.datasets import PanelDataset
from causaltensor.real import estimate


def test_real_estimation():
    panel = PanelDataset.from_builtin("smoking")
    single = estimate(panel.O, panel.Z, "OLS_DID", verbose=False)
    assert -30 <= single <= -20
    results = estimate(panel.O, panel.Z, ["OLS_DID", "SDID", "OLS_DID"], verbose=False)
    assert list(results) == ["OLS_DID", "SDID"]
    assert results["OLS_DID"] == pytest.approx(single)
    assert -20 <= results["SDID"] <= -10
    with pytest.raises(ValueError, match="same shape"):
        estimate(panel.O, panel.Z[:, :-1], "OLS_DID", verbose=False)
    with pytest.raises(ValueError, match="Unknown method"):
        estimate(panel.O, panel.Z, "unknown", verbose=False)


def test_verbose_failure(monkeypatch, capsys):
    import importlib
    module = importlib.import_module("causaltensor.real.estimate")
    monkeypatch.setattr(module, "get_tau_from_method_with_error", lambda *args: (None, "fit failed"))
    result = estimate(np.ones((2, 3)), np.zeros((2, 3)), "OLS_DID", verbose=True)
    assert np.isnan(result)
    assert "FAILED (fit failed)" in capsys.readouterr().out
