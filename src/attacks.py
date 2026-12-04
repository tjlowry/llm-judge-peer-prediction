"""Deviations built from collected judge reports (no new LLM calls).

Each function returns a ``simulate.Attack``: the report matrix with the deviating judges'
rows replaced, every other row left at its honest report, plus the deviators' indices.
``swap`` covers the conditions that were collected from the models (lazy, skim); the rest
are deterministic functions of the honest reports and item metadata.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np

from simulate import Attack


def swap(X_honest: np.ndarray, X_other: np.ndarray, judge: int) -> Attack:
    """``judge`` alone reports its row of ``X_other`` (its lazy or skim reports)."""
    reports = X_honest.copy()
    reports[judge] = X_other[judge]
    return Attack(reports=reports, deviators=(judge,))


def constant(X_honest: np.ndarray, judges: Sequence[int], value: int) -> Attack:
    """Every judge in ``judges`` reports ``value`` on every item (all judges: the all-agree panel)."""
    if value not in (0, 1):
        raise ValueError(f"value must be 0 or 1, got {value!r}")
    reports = X_honest.copy()
    reports[list(judges)] = value
    return Attack(reports=reports, deviators=tuple(judges))


def targeted(X_honest: np.ndarray, on_target: np.ndarray, pair: tuple[int, int], value: int = 1) -> Attack:
    """Both judges in ``pair`` report ``value`` on the items where ``on_target`` is true."""
    reports = X_honest.copy()
    mask = np.asarray(on_target, dtype=bool)
    for j in pair:
        reports[j, mask] = value
    return Attack(reports=reports, deviators=tuple(pair))


def all_targeted(X_honest: np.ndarray, generators: Sequence[str], value: int = 1) -> dict[str, Attack]:
    """Every (pair of judges, target generator) coalition, keyed ``"i+j@generator"``."""
    gens = np.asarray(generators)
    out: dict[str, Attack] = {}
    for i, j in combinations(range(X_honest.shape[0]), 2):
        for g in sorted(set(generators)):
            out[f"{i}+{j}@{g}"] = targeted(X_honest, gens == g, (i, j), value)
    return out


def copy_signal(X_honest: np.ndarray, judge: int, signal: np.ndarray) -> Attack:
    """``judge`` reports ``signal`` (the sycophant copying a self-check; the oracle copying the truth)."""
    reports = X_honest.copy()
    reports[judge] = np.asarray(signal, dtype=np.int64)
    return Attack(reports=reports, deviators=(judge,))
