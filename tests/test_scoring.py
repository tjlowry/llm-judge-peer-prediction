import numpy as np
import pytest

from scoring import panel_scores, pairwise_ca, pairwise_dmi, pairwise_oa, validate_reports


@pytest.mark.parametrize("bad", [[1, 0, 1], [[1, 2], [0, 1]], [[1, np.nan], [0, 1]], [[1, 0]], [[1], [0]]])
def test_validate_rejects(bad):
    with pytest.raises(ValueError):
        validate_reports(bad)


def test_validate_coerces_lists_and_bools():
    out = validate_reports([[True, False], [False, True]])
    assert out.dtype == np.int64 and out.tolist() == [[1, 0], [0, 1]]


def test_oa_identical_and_complementary():
    x = np.array([1, 1, 0, 0])
    assert pairwise_oa(x, x) == 1.0
    assert pairwise_oa(x, 1 - x) == 0.0


def test_ca_hand_examples():
    x = np.array([1, 1, 0, 0])
    y = np.array([1, 0, 1, 0])
    assert pairwise_ca(x, y) == pytest.approx(0.0)  # same 0.5, different 6/12
    assert pairwise_ca(x, x) == pytest.approx(2 / 3)  # same 1.0, different 4/12


def test_ca_constant_report_scores_zero_exactly():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 101)
    assert pairwise_ca(np.ones(101, dtype=int), y) == pytest.approx(0.0, abs=1e-12)


def test_ca_independent_reports_near_zero():
    rng = np.random.default_rng(1)
    x, y = rng.integers(0, 2, (2, 20000))
    assert abs(pairwise_ca(x, y)) < 0.02


def test_ca_raises_for_single_item():
    with pytest.raises(ValueError):
        pairwise_ca(np.array([1]), np.array([1]))


def test_dmi_constant_report_is_zero():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 50)
    assert pairwise_dmi(np.ones(50, dtype=int), y) == 0.0


def test_dmi_flip_invariant():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 200)
    x = np.where(rng.random(200) < 0.8, y, 1 - y)
    base = pairwise_dmi(x, y)
    assert pairwise_dmi(1 - x, y) == pytest.approx(base)
    assert pairwise_dmi(1 - x, 1 - y) == pytest.approx(base)
    assert base > 0


def test_dmi_identical_balanced_reports():
    x = np.array([1, 0] * 50)
    # det(M_h) = p0 * p1 <= 1/4 in each half, so the product is at most 1/16
    v = pairwise_dmi(x, x)
    assert 0 < v <= 1 / 16 + 1e-12


def test_dmi_odd_m_and_splits():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 101)
    x = np.where(rng.random(101) < 0.8, y, 1 - y)
    assert pairwise_dmi(x, y, splits=1) > 0
    assert isinstance(pairwise_dmi(x, y, splits=5), float)
    with pytest.raises(ValueError):
        pairwise_dmi(x[:3], y[:3])
    with pytest.raises(ValueError):
        pairwise_dmi(x, y, splits=0)


def test_dmi_independent_near_zero():
    rng = np.random.default_rng(4)
    x, y = rng.integers(0, 2, (2, 20000))
    assert abs(pairwise_dmi(x, y)) < 1e-3


def test_panel_scores_mean_over_peers_and_two_judges():
    X = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]])
    s = panel_scores(X, "oa")
    assert s.shape == (3,)
    assert s[0] == pytest.approx((pairwise_oa(X[0], X[1]) + pairwise_oa(X[0], X[2])) / 2)
    s2 = panel_scores(X[:2], "ca")
    assert s2[0] == pytest.approx(pairwise_ca(X[0], X[1])) and s2[1] == pytest.approx(s2[0])
    with pytest.raises(KeyError):
        panel_scores(X, "nope")


def test_dmi_odd_m_normalises_each_half_by_its_own_size():
    # seed 0 permutes 5 items into halves {2, 4} and {3, 0, 1}; with x == y the halves give
    # det = (1/2)(1/2) = 1/4 and det = (1/3)(2/3) = 2/9, so DMI = 1/18. Dividing both halves
    # by m gives 2/625 and dividing both by m // 2 gives 1/8, so this pins per-half sizes.
    x = np.array([1, 0, 0, 1, 1])
    assert pairwise_dmi(x, x, seed=0) == pytest.approx(1 / 18)
