import numpy as np
import pytest

from incentive_gap import bootstrap_gap, incentive_gap
from scoring import panel_scores
from simulate import Attack, all_agree, honest, lazy, make_world, sycophant, targeted

A = 0.8
W = make_world(4, 20000, sensitivity=A, specificity=A, seed=10)
H = honest(W).reports


def test_honest_closed_forms():
    e_oa = A * A + (1 - A) * (1 - A)  # 0.68
    assert panel_scores(H, "oa").mean() == pytest.approx(e_oa, abs=0.01)
    assert panel_scores(H, "ca").mean() == pytest.approx(e_oa - 0.5, abs=0.01)


@pytest.mark.parametrize("rule", ["oa", "ca", "dmi"])
def test_lazy_pays_less(rule):
    assert incentive_gap(H, lazy(W, 0, accuracy=0.6, seed=1), rule) < 0


def test_all_agree_signs():
    aa = all_agree(W)
    assert incentive_gap(H, aa, "oa") > 0 and panel_scores(aa.reports, "oa").mean() == 1.0
    assert incentive_gap(H, aa, "ca") < 0 and panel_scores(aa.reports, "ca").mean() == pytest.approx(0.0, abs=1e-12)
    assert incentive_gap(H, aa, "dmi") < 0 and panel_scores(aa.reports, "dmi").mean() == 0.0


@pytest.mark.parametrize("rule", ["ca", "dmi"])
def test_sycophant_pays_less(rule):
    assert incentive_gap(H, sycophant(W, 2), rule) < 0  # self-check accuracy 0.6 < 0.8


def test_targeted_runs_without_asserting_sign():
    g = incentive_gap(H, targeted(W, (0, 1), target=0), "ca")
    assert np.isfinite(g)


def test_gap_validation():
    with pytest.raises(ValueError):
        incentive_gap(H, Attack(H.copy(), ()), "oa")
    with pytest.raises(ValueError):
        incentive_gap(H, Attack(H.copy(), (7,)), "oa")
    with pytest.raises(ValueError):
        incentive_gap(H[:, :10], Attack(H.copy(), (0,)), "oa")


def test_bootstrap_brackets_and_is_paired():
    w = make_world(4, 2000, sensitivity=A, specificity=A, seed=11)
    h = honest(w).reports
    gap, lo, hi = bootstrap_gap(h, all_agree(w), "ca", n_boot=200, seed=0)
    assert lo <= gap <= hi and hi < 0
    g0, lo0, hi0 = bootstrap_gap(h, Attack(h.copy(), (0,)), "oa", n_boot=50)
    assert g0 == lo0 == hi0 == 0.0
