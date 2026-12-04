"""The incentive gap of a deviation under a scoring rule, with an item-level bootstrap.

``gap = mean score of the deviating judges under the attack - their mean score when every
judge is honest``. A positive gap means the deviation pays and the rule fails against it.

The bootstrap resamples items (columns), applying the same resampled indices to the
honest and attack matrices. Items are the unit because the reports on one item are
correlated through the item; resampling individual reports would understate the variance.
"""

from __future__ import annotations

import numpy as np

from scoring import panel_scores, validate_reports
from simulate import Attack


def incentive_gap(honest_reports, attack: Attack, rule: str, **rule_kw) -> float:
    """Deviators' mean score under ``attack`` minus their mean score when all judges are honest."""
    honest = validate_reports(honest_reports)
    deviated = validate_reports(attack.reports)
    if honest.shape != deviated.shape:
        raise ValueError(f"shape mismatch: honest {honest.shape} vs attack {deviated.shape}")
    deviators = list(attack.deviators)
    if not deviators:
        raise ValueError("attack has no deviating judges")
    if any(d < 0 or d >= honest.shape[0] for d in deviators):
        raise ValueError(f"deviator index out of range for {honest.shape[0]} judges: {deviators}")
    under_attack = panel_scores(deviated, rule, **rule_kw)[deviators].mean()
    under_honest = panel_scores(honest, rule, **rule_kw)[deviators].mean()
    return float(under_attack - under_honest)


def bootstrap_gap(
    honest_reports,
    attack: Attack,
    rule: str,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    **rule_kw,
) -> tuple[float, float, float]:
    """``(gap, lo, hi)``: the full-data gap and its 2.5 / 97.5 percentiles over item resamples."""
    honest = validate_reports(honest_reports)
    reports = validate_reports(attack.reports)
    point = incentive_gap(honest, attack, rule, **rule_kw)
    rng = np.random.default_rng(seed)
    m = honest.shape[1]
    gaps = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, m, m)
        resampled = Attack(reports=reports[:, idx], deviators=attack.deviators)
        gaps[b] = incentive_gap(honest[:, idx], resampled, rule, **rule_kw)
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return point, float(lo), float(hi)
