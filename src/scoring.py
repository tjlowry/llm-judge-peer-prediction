"""Peer-prediction scoring rules for a panel of binary judges.

A report matrix ``X`` has shape ``(n, m)``: ``X[i, t]`` is judge ``i``'s label on
item ``t``, ``1`` for faithful and ``0`` for unfaithful. Every rule scores a judge as
the mean over its ``n - 1`` peers of a pairwise score:

* output agreement (OA): the fraction of items the pair agrees on;
* correlated agreement (CA, Dasgupta & Ghosh 2013, binary form): agreement on the
  same item minus the exact mean agreement over all ordered pairs of distinct items;
* determinant mutual information (DMI, Kong 2020): items are split into two halves by a
  seeded permutation and the score is the product of the determinants of the two
  normalised 2x2 joint-count matrices.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

PairwiseRule = Callable[..., float]


def validate_reports(X) -> np.ndarray:
    """Coerce ``X`` to an ``int64`` ``(n, m)`` matrix of 0/1 reports or raise ``ValueError``."""
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"reports must be a 2-D (judges x items) matrix, got ndim={arr.ndim}")
    if arr.dtype == bool:
        arr = arr.astype(np.int64)
    if arr.dtype.kind not in "iuf":
        raise ValueError(f"reports must be numeric 0/1, got dtype {arr.dtype}")
    if arr.dtype.kind == "f" and not np.isfinite(arr).all():
        raise ValueError("reports contain NaN or inf; missing labels must be handled before scoring")
    if not np.isin(arr, (0, 1)).all():
        raise ValueError("reports must contain only 0 and 1")
    n, m = arr.shape
    if n < 2:
        raise ValueError(f"need at least 2 judges, got {n}")
    if m < 2:
        raise ValueError(f"need at least 2 items, got {m}")
    return arr.astype(np.int64)


def pairwise_oa(x: np.ndarray, y: np.ndarray) -> float:
    """Output agreement: fraction of items on which the two judges give the same label."""
    return float(np.mean(x == y))


def pairwise_ca(x: np.ndarray, y: np.ndarray) -> float:
    """Correlated agreement (binary): same-item agreement minus different-item agreement.

    The different-item term is exact over all ``m (m - 1)`` ordered pairs of distinct
    items: the number of agreeing ``(t, t')`` pairs overall is ``n1x n1y + n0x n0y``, from
    which the ``m`` same-item pairs are removed.
    """
    m = len(x)
    if m < 2:
        raise ValueError("correlated agreement needs at least 2 items")
    same = float(np.sum(x == y))
    n1x, n1y = float(np.sum(x)), float(np.sum(y))
    all_pairs = n1x * n1y + (m - n1x) * (m - n1y)
    different = (all_pairs - same) / (m * (m - 1))
    return same / m - different


def _joint(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Normalised 2x2 joint-count matrix of ``(x, y)`` labels."""
    return np.bincount(2 * x + y, minlength=4).reshape(2, 2) / len(x)


def pairwise_dmi(x: np.ndarray, y: np.ndarray, *, splits: int = 1, seed: int = 0) -> float:
    """Determinant mutual information, averaged over ``splits`` seeded half/half splits."""
    m = len(x)
    if m < 4:
        raise ValueError("DMI needs at least 4 items (2 per half)")
    if splits < 1:
        raise ValueError("splits must be at least 1")
    total = 0.0
    for k in range(splits):
        perm = np.random.default_rng(seed + k).permutation(m)
        first, second = perm[: m // 2], perm[m // 2 :]
        total += float(np.linalg.det(_joint(x[first], y[first])) * np.linalg.det(_joint(x[second], y[second])))
    return total / splits


RULES: dict[str, PairwiseRule] = {"oa": pairwise_oa, "ca": pairwise_ca, "dmi": pairwise_dmi}


def panel_scores(X, rule: str, **rule_kw) -> np.ndarray:
    """Score every judge under ``rule``: the mean pairwise score against each other judge."""
    pair = RULES[rule]
    reports = validate_reports(X)
    n = reports.shape[0]
    scores = np.empty(n)
    for i in range(n):
        scores[i] = np.mean([pair(reports[i], reports[j], **rule_kw) for j in range(n) if j != i])
    return scores
