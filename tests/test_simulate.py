import numpy as np
import pytest

from simulate import all_agree, honest, lazy, make_world, noisy_signal, sycophant, targeted


def test_world_shapes_and_values():
    w = make_world(4, 500, sensitivity=0.8, specificity=0.7, n_generators=3, seed=1)
    assert w.truth.shape == (500,) and w.signals.shape == (4, 500) and w.self_check.shape == (500,)
    for arr in (w.truth, w.signals, w.self_check):
        assert set(np.unique(arr)) <= {0, 1}
    assert set(np.unique(w.generator)) == {0, 1, 2}


def test_signal_accuracy_and_conditional_independence():
    w = make_world(2, 40000, sensitivity=0.8, specificity=0.7, seed=2)
    pos, neg = w.truth == 1, w.truth == 0
    assert w.signals[0, pos].mean() == pytest.approx(0.8, abs=0.02)
    assert 1 - w.signals[0, neg].mean() == pytest.approx(0.7, abs=0.02)
    assert abs(np.corrcoef(w.signals[0, pos], w.signals[1, pos])[0, 1]) < 0.03


def test_per_judge_accuracy_sequence():
    w = make_world(2, 40000, sensitivity=[0.9, 0.6], specificity=[0.9, 0.6], seed=3)
    assert w.signals[0, w.truth == 1].mean() > w.signals[1, w.truth == 1].mean()


def test_noisy_signal_is_seeded():
    t = np.array([1, 0] * 10)
    a = noisy_signal(np.random.default_rng(0), t, 0.8, 0.8)
    b = noisy_signal(np.random.default_rng(0), t, 0.8, 0.8)
    assert (a == b).all()


def test_strategies():
    w = make_world(4, 300, sensitivity=0.8, specificity=0.8, seed=4)
    h = honest(w)
    assert (h.reports == w.signals).all() and h.deviators == () and h.reports is not w.signals
    lz = lazy(w, 1, accuracy=0.6)
    assert lz.deviators == (1,) and (lz.reports[[0, 2, 3]] == w.signals[[0, 2, 3]]).all()
    assert (lz.reports[1] != w.signals[1]).any()
    aa = all_agree(w)
    assert aa.reports.all() and aa.deviators == (0, 1, 2, 3)
    tg = targeted(w, (0, 2), target=1)
    on = w.generator == 1
    assert tg.deviators == (0, 2) and tg.reports[0, on].all() and tg.reports[2, on].all()
    assert (tg.reports[0, ~on] == w.signals[0, ~on]).all() and (tg.reports[[1, 3]] == w.signals[[1, 3]]).all()
    sy = sycophant(w, 3)
    assert sy.deviators == (3,) and (sy.reports[3] == w.self_check).all() and (sy.reports[:3] == w.signals[:3]).all()
