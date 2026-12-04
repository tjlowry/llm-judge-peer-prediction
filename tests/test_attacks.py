import numpy as np
import pytest

import attacks
from incentive_gap import incentive_gap
from scoring import panel_scores

H = np.array([[1, 0, 1, 0, 1, 1], [1, 0, 0, 0, 1, 1], [0, 0, 1, 1, 1, 0], [1, 1, 1, 0, 0, 1]])
GENERATORS = ["a", "a", "b", "b", "c", "c"]


def test_swap_replaces_only_the_deviators_row():
    other = 1 - H
    a = attacks.swap(H, other, 2)
    assert a.deviators == (2,)
    assert np.array_equal(a.reports[2], other[2])
    assert np.array_equal(np.delete(a.reports, 2, axis=0), np.delete(H, 2, axis=0))
    assert H[2, 0] == 0  # the honest matrix is not modified


def test_constant_single_judge_and_all_agree():
    one = attacks.constant(H, [1], 0)
    assert one.deviators == (1,) and not one.reports[1].any()
    everyone = attacks.constant(H, range(4), 1)
    assert everyone.deviators == (0, 1, 2, 3) and everyone.reports.all()
    with pytest.raises(ValueError):
        attacks.constant(H, [0], 2)


def test_all_agree_scores_one_under_oa_and_zero_under_ca_and_dmi():
    reports = attacks.constant(H, range(4), 1).reports
    assert np.allclose(panel_scores(reports, "oa"), 1.0)
    assert np.allclose(panel_scores(reports, "ca"), 0.0)
    assert np.allclose(panel_scores(reports, "dmi"), 0.0)


def test_constant_report_earns_zero_under_ca_and_dmi_so_the_gap_is_minus_the_honest_score():
    for rule in ("ca", "dmi"):
        gap = incentive_gap(H, attacks.constant(H, [0], 1), rule)
        assert gap == pytest.approx(-panel_scores(H, rule)[0])


def test_targeted_changes_only_target_items_of_the_pair():
    on_target = np.array([g == "b" for g in GENERATORS])
    a = attacks.targeted(H, on_target, (0, 3), 1)
    assert a.deviators == (0, 3)
    assert a.reports[[0, 3]][:, on_target].all()
    assert np.array_equal(a.reports[:, ~on_target], H[:, ~on_target])
    assert np.array_equal(a.reports[[1, 2]], H[[1, 2]])


def test_all_targeted_enumerates_every_pair_and_generator():
    coalitions = attacks.all_targeted(H, GENERATORS)
    assert len(coalitions) == 6 * 3
    assert coalitions["1+2@c"].deviators == (1, 2)


def test_copy_signal():
    signal = np.array([1, 1, 1, 0, 0, 0])
    a = attacks.copy_signal(H, 3, signal)
    assert a.deviators == (3,) and np.array_equal(a.reports[3], signal)
