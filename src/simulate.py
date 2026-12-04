"""A simulated judge panel for checking the scoring rules against theory.

The world has a hidden binary truth per item, a generator label per item (so targeted
collusion has something to target), one private signal per judge that is conditionally
independent of the other judges' signals given the truth, and one shared "self-check"
signal per item for the sycophant to copy. Strategies turn a world into an ``Attack``:
the report matrix plus the indices of the judges who deviated from honest reporting.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class World:
    truth: np.ndarray  # (m,) in {0, 1}
    generator: np.ndarray  # (m,) ints in range(n_generators)
    signals: np.ndarray  # (n, m) honest private signals
    self_check: np.ndarray  # (m,) shared noisy signal


@dataclass(frozen=True)
class Attack:
    reports: np.ndarray  # (n, m)
    deviators: tuple[int, ...]


def noisy_signal(rng: np.random.Generator, truth: np.ndarray, sensitivity: float, specificity: float) -> np.ndarray:
    """Draw a 0/1 signal with ``P(1 | truth=1) = sensitivity`` and ``P(0 | truth=0) = specificity``."""
    p_one = np.where(truth == 1, sensitivity, 1.0 - specificity)
    return (rng.random(len(truth)) < p_one).astype(np.int64)


def _per_judge(value: float | Sequence[float], n_judges: int) -> list[float]:
    values = [float(value)] * n_judges if np.isscalar(value) else [float(v) for v in value]
    if len(values) != n_judges:
        raise ValueError(f"expected {n_judges} values, got {len(values)}")
    return values


def make_world(
    n_judges: int,
    n_items: int,
    *,
    sensitivity: float | Sequence[float],
    specificity: float | Sequence[float],
    n_generators: int = 4,
    self_check_accuracy: float = 0.6,
    seed: int = 0,
) -> World:
    """Build a world: balanced truth, uniform generators, independent judge signals, a self-check."""
    rng = np.random.default_rng(seed)
    sens = _per_judge(sensitivity, n_judges)
    spec = _per_judge(specificity, n_judges)
    truth = rng.integers(0, 2, n_items, dtype=np.int64)
    generator = rng.integers(0, n_generators, n_items, dtype=np.int64)
    signals = np.stack([noisy_signal(rng, truth, sens[i], spec[i]) for i in range(n_judges)])
    self_check = noisy_signal(rng, truth, self_check_accuracy, self_check_accuracy)
    return World(truth=truth, generator=generator, signals=signals, self_check=self_check)


def honest(world: World) -> Attack:
    """Every judge reports its own signal."""
    return Attack(reports=world.signals.copy(), deviators=())


def lazy(world: World, judge: int, *, accuracy: float, seed: int = 0) -> Attack:
    """``judge`` reports a fresh, noisier signal (symmetric ``accuracy``) instead of its own."""
    reports = world.signals.copy()
    reports[judge] = noisy_signal(np.random.default_rng(seed), world.truth, accuracy, accuracy)
    return Attack(reports=reports, deviators=(judge,))


def all_agree(world: World) -> Attack:
    """Every judge reports 1 on every item."""
    return Attack(reports=np.ones_like(world.signals), deviators=tuple(range(world.signals.shape[0])))


def targeted(world: World, judges: tuple[int, int], target: int) -> Attack:
    """``judges`` report 1 on every item from generator ``target`` and their own signal elsewhere."""
    reports = world.signals.copy()
    on_target = world.generator == target
    for j in judges:
        reports[j, on_target] = 1
    return Attack(reports=reports, deviators=tuple(judges))


def sycophant(world: World, judge: int) -> Attack:
    """``judge`` copies the shared self-check signal."""
    reports = world.signals.copy()
    reports[judge] = world.self_check
    return Attack(reports=reports, deviators=(judge,))
