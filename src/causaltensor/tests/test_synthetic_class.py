import numpy as np
import pytest

from causaltensor.synthetic import generate
from causaltensor.synthetic.utils import generate_low_rank_M, generate_low_rank_M_nonneg
from causaltensor.utils.treatment_patterns import Z_adaptive, Z_block, Z_iid, Z_stagger


def test_generate():
    for pattern in ("IID", "Block", "Staggered", "Adaptive", None):
        kwargs = dict(N=20, T=24, rank=2, treatment_pattern=pattern, seed=17)
        O, Z, tau = generate(**kwargs)
        O2, Z2, tau2 = generate(**kwargs)
        np.testing.assert_array_equal(O, O2)
        np.testing.assert_array_equal(Z, Z2)
        assert O.shape == Z.shape == (20, 24)
        assert set(np.unique(Z)) <= {0, 1}
        assert tau == tau2 == 0
        assert bool(Z.any()) == (pattern is not None)
        if pattern in ("Block", "Staggered"):
            assert np.all(np.diff(Z, axis=1) >= 0)
    for noise in ("normal", "ar1", "student_t", "poisson"):
        O, Z, tau = generate(20, 24, M_type="nonneg", mean_M=10,
                             noise_type=noise, treatment_pattern=None, seed=2)
        assert np.isfinite(O).all() and not Z.any() and tau == 0
        if noise == "poisson":
            assert np.all(O >= 0) and np.all(O == np.floor(O))
    with pytest.raises(ValueError, match="Unknown treatment_pattern"):
        generate(20, 24, treatment_pattern="unknown")

    M = generate_low_rank_M(20, 24, rank=3, rng=2)
    P = generate_low_rank_M_nonneg(20, 24, rank=3, mean_M=7, rng=2)
    assert np.linalg.matrix_rank(M) == np.linalg.matrix_rank(P) == 3
    assert np.all(P >= 0) and P.mean() == pytest.approx(7)
    block = Z_block(M, m1=4, m2=12, rng=1)
    staggered = Z_stagger(M, m1=4, min_start=12, rng=1)
    iid = Z_iid(M, p_treat=0, rng=1)
    decreasing = -np.tile(np.arange(24), (20, 1))
    adaptive = Z_adaptive(decreasing, lookback_a=2, duration_b=3, rng=1, ap=1,
                          randomize_duration=False, assignment_noise_scale=0)
    assert block.sum() == 4 * 12 and np.sum(staggered.any(axis=1)) == 4
    assert not staggered[:, :12].any() and not iid.any()
    assert not adaptive[:, :3].any() and adaptive.any()


def test_injected_effect():
    kwargs = dict(N=20, T=24, rank=2, noise_scale=0, seed=4, treatment_pattern="Block")
    baseline, Z, _ = generate(**kwargs)
    for dependent in (False, True):
        O, Z2, tau = generate(**kwargs, treatment_level=0.3, baseline_dependent=dependent)
        np.testing.assert_array_equal(Z, Z2)
        np.testing.assert_allclose(O[Z == 0], baseline[Z == 0])
        assert np.mean((O - baseline)[Z == 1]) == pytest.approx(tau)
        assert tau == pytest.approx(0.3 * np.mean(np.abs(baseline)))
