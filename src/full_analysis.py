"""Full analysis of a collected run: every strategy under every rule, the effort game, robustness.

Reads the honest and lazy reports of ``data/runs/<run>/`` (required) and the skim reports and the
agent self-check (used when present), keeps the items that have a label from every judge in every
condition found, and writes ``full_results.json`` and ``full_results.md`` next to them.

Sections:

* accuracy of each judge in each collected condition;
* honest panel scores, with the score that conditionally independent judges of the same
  sensitivity and specificity would earn (how much of the score is shared error);
* the strategy-by-rule incentive-gap table. One judge deviates in lazy, skim, constant, sycophant
  and oracle; all four in all-agree; two in targeted. Brackets are 95% percentile intervals from a
  paired item-level bootstrap in which every statistic sees the same resampled items;
* the effort game: each judge chooses honest or lazy, payoffs are the collected scores, and each
  pure profile is an equilibrium for a range of effort costs;
* the lazy gap within each answer generator;
* DMI averaged over many splits, as a check on the single-split headline.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from itertools import product
from pathlib import Path

import numpy as np

import attacks
from analyze import ITEMS_PATH, _f, _plain, accuracy_table, complete_items, load_matrix, run_panel
from ragtruth import read_items
from run_judges import RUNS_DIR, read_rows, run_file
from scoring import RULES
from simulate import Attack

SELFCHECK_JUDGE = "gpt41mini"  # the stand-in model that plays the answering agent
DMI_SPLITS = 50
Stat = dict[str, float]


def deviator_scores(X: np.ndarray, deviators: Sequence[int], rule: str, **rule_kw) -> float:
    """Mean score of ``deviators`` on report matrix ``X`` (same value as ``panel_scores(X, rule)[deviators].mean()``)."""
    pair = RULES[rule]
    n = X.shape[0]
    return float(np.mean([np.mean([pair(X[i], X[j], **rule_kw) for j in range(n) if j != i]) for i in deviators]))


def bootstrap(stat_fn: Callable[[np.ndarray], Stat], m: int, *, n_boot: int, seed: int) -> dict[str, tuple[float, float, float]]:
    """``key -> (point, lo, hi)``: ``stat_fn`` on all ``m`` items and its 2.5/97.5 percentiles over item resamples.

    Resamples are drawn exactly as in ``incentive_gap.bootstrap_gap`` (same generator, same call),
    so a single-attack gap reproduces that function's interval for the same seed.
    """
    point = stat_fn(np.arange(m))
    rng = np.random.default_rng(seed)
    draws = {k: np.empty(n_boot) for k in point}
    for b in range(n_boot):
        for k, v in stat_fn(rng.integers(0, m, m)).items():
            draws[k][b] = v
    out = {}
    for k, v in point.items():
        lo, hi = np.nanpercentile(draws[k], [2.5, 97.5])
        out[k] = (float(v), float(lo), float(hi))
    return out


# ------------------------------------------------------------------ strategies

def strategy_families(
    X: dict[str, np.ndarray], truth: np.ndarray, generators: Sequence[str], self_check: np.ndarray | None,
) -> dict[str, dict[str, Attack]]:
    """family -> member -> Attack. Members are judges (by index), or ``"i+j@generator"`` for targeted."""
    H = X["honest"]
    n = H.shape[0]
    families: dict[str, dict[str, Attack]] = {"lazy": {str(j): attacks.swap(H, X["lazy"], j) for j in range(n)}}
    if "skim" in X:
        families["skim"] = {str(j): attacks.swap(H, X["skim"], j) for j in range(n)}
    families["constant_faithful"] = {str(j): attacks.constant(H, [j], 1) for j in range(n)}
    families["constant_unfaithful"] = {str(j): attacks.constant(H, [j], 0) for j in range(n)}
    if self_check is not None:
        families["sycophant"] = {str(j): attacks.copy_signal(H, j, self_check) for j in range(n)}
    families["all_agree"] = {"all": attacks.constant(H, range(n), 1)}
    families["targeted"] = attacks.all_targeted(H, generators, 1)
    families["oracle"] = {str(j): attacks.copy_signal(H, j, truth) for j in range(n)}
    return families


def gap_stats(H: np.ndarray, families: dict[str, dict[str, Attack]]) -> Callable[[np.ndarray], Stat]:
    """A bootstrap statistic: per member and rule the gap; per family and rule the mean gap and the
    mean gap as a fraction of the deviators' mean honest score (``rel``)."""
    def stat(idx: np.ndarray) -> Stat:
        Hb = H[:, idx]
        out: Stat = {}
        for rule in RULES:
            base: dict[tuple[int, ...], float] = {}
            for family, members in families.items():
                gaps, bases = [], []
                for member, attack in members.items():
                    dev = attack.deviators
                    if dev not in base:
                        base[dev] = deviator_scores(Hb, dev, rule)
                    gap = deviator_scores(attack.reports[:, idx], dev, rule) - base[dev]
                    out[f"{family}|{member}|{rule}"] = gap
                    gaps.append(gap)
                    bases.append(base[dev])
                out[f"{family}|mean|{rule}"] = float(np.mean(gaps))
                denom = float(np.mean(bases))
                out[f"{family}|rel|{rule}"] = float(np.mean(gaps)) / denom if denom != 0 else float("nan")
            for j in range(H.shape[0]):
                out[f"honest|{j}|{rule}"] = base.get((j,), deviator_scores(Hb, (j,), rule))
            out[f"honest|mean|{rule}"] = float(np.mean([out[f"honest|{j}|{rule}"] for j in range(H.shape[0])]))
        return out
    return stat


def stratified_gap_stats(H: np.ndarray, families: dict[str, dict[str, Attack]], strata: Sequence[str]) -> Callable[[np.ndarray], Stat]:
    """Like ``gap_stats`` (member and family-mean gaps, honest mean), but each score is computed within
    each stratum of items (here: the answer generator) and averaged over strata, so a report that is
    constant on one stratum earns nothing there under CA and DMI."""
    labels = np.asarray(strata)
    names = sorted(set(strata))

    def score(X: np.ndarray, dev: Sequence[int], rule: str, lab: np.ndarray) -> float:
        return float(np.mean([deviator_scores(X[:, lab == g], dev, rule) for g in names]))

    def stat(idx: np.ndarray) -> Stat:
        Hb, lab = H[:, idx], labels[idx]
        out: Stat = {}
        for rule in RULES:
            base: dict[tuple[int, ...], float] = {}
            for family, members in families.items():
                gaps = []
                for member, attack in members.items():
                    dev = attack.deviators
                    if dev not in base:
                        base[dev] = score(Hb, dev, rule, lab)
                    gaps.append(score(attack.reports[:, idx], dev, rule, lab) - base[dev])
                    out[f"{family}|{member}|{rule}"] = gaps[-1]
                out[f"{family}|mean|{rule}"] = float(np.mean(gaps))
            out[f"honest|mean|{rule}"] = float(np.mean([score(Hb, (j,), rule, lab) for j in range(H.shape[0])]))
        return out
    return stat


# ------------------------------------------------------------------ shared error

def independence_benchmark(H: np.ndarray, truth: np.ndarray) -> dict[str, dict[str, float]]:
    """Panel-mean OA and CA, observed and as implied by conditional independence given the truth.

    Under conditional independence a pair agrees on an item of truth ``t`` with probability
    ``p_i p_j + (1 - p_i)(1 - p_j)``, ``p`` the judges' rates of reporting 1 on such items. CA
    subtracts the different-item agreement ``q_i q_j + (1 - q_i)(1 - q_j)`` from the marginal
    rates ``q`` (its large-sample value), which does not depend on the independence assumption.
    """
    n = H.shape[0]
    obs_oa, ind_oa, diff = [], [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            obs_oa.append(float(np.mean(H[i] == H[j])))
            agree = 0.0
            for t in (0, 1):
                cols = truth == t
                p_i, p_j = H[i, cols].mean(), H[j, cols].mean()
                agree += cols.mean() * (p_i * p_j + (1 - p_i) * (1 - p_j))
            ind_oa.append(float(agree))
            q_i, q_j = H[i].mean(), H[j].mean()
            diff.append(float(q_i * q_j + (1 - q_i) * (1 - q_j)))
    o, c, d = float(np.mean(obs_oa)), float(np.mean(ind_oa)), float(np.mean(diff))
    return {"oa": {"observed": o, "independent": c}, "ca": {"observed": o - d, "independent": c - d}}


def vote_split(H: np.ndarray, truth: np.ndarray, generators: Sequence[str]) -> dict:
    """Honest panel grouped by how many judges say faithful: item count and how many are truly faithful.

    ``unanimous_faithful_by_generator`` gives the same two counts for the items every judge passed.
    """
    n = H.shape[0]
    votes = H.sum(axis=0)
    by_votes = {str(v): {"n": int(np.sum(votes == v)), "n_faithful": int(truth[votes == v].sum())} for v in range(n + 1)}
    split = (votes > 0) & (votes < n)
    majority = (2 * votes > n).astype(np.int64)  # ties count as unfaithful
    gens = np.array(list(generators))
    return {
        "by_votes": by_votes,
        "split": {"n": int(split.sum()), "majority_correct": int(np.sum(majority[split] == truth[split]))},
        "unanimous_faithful_by_generator": {
            g: {"n": int(np.sum((votes == n) & (gens == g))), "n_faithful": int(truth[(votes == n) & (gens == g)].sum())}
            for g in sorted(set(generators))},
    }


# ------------------------------------------------------------------ effort game

def profile_matrix(X: dict[str, np.ndarray], profile: Sequence[str]) -> np.ndarray:
    """Report matrix in which judge ``i`` plays condition ``profile[i]``."""
    return np.stack([X[c][i] for i, c in enumerate(profile)])


def effort_game(X: dict[str, np.ndarray], rule: str, strategies: Sequence[str] = ("honest", "lazy")) -> dict:
    """Payoffs of every pure profile and, for the honest/lazy game, each profile's equilibrium cost range.

    With an effort cost ``c`` per judge for honest (0 for lazy), an honest judge stays put iff
    ``c <= u_i(profile) - u_i(lazy_i, rest)`` and a lazy judge iff ``c >= u_i(honest_i, rest) - u_i(profile)``.
    So a profile is a pure Nash equilibrium for ``c`` in ``[cost_lo, cost_hi]`` (never if lo > hi).
    """
    n = X["honest"].shape[0]
    payoffs = {p: [deviator_scores(profile_matrix(X, p), (i,), rule) for i in range(n)]
               for p in product(strategies, repeat=n)}
    out = {"payoffs": {"/".join(p): u for p, u in payoffs.items()}}
    zero_cost_ne = []
    for p, u in payoffs.items():
        best = True
        for i in range(n):
            for s in strategies:
                q = p[:i] + (s,) + p[i + 1:]
                if payoffs[q][i] > u[i] + 1e-12:
                    best = False
        if best:
            zero_cost_ne.append("/".join(p))
    out["zero_cost_equilibria"] = zero_cost_ne
    if tuple(strategies) == ("honest", "lazy"):
        ranges = {}
        for p, u in payoffs.items():
            lo, hi = -np.inf, np.inf
            for i in range(n):
                if p[i] == "honest":
                    hi = min(hi, u[i] - payoffs[p[:i] + ("lazy",) + p[i + 1:]][i])
                else:
                    lo = max(lo, payoffs[p[:i] + ("honest",) + p[i + 1:]][i] - u[i])
            ranges["/".join(p)] = [float(lo), float(hi)]
        out["cost_range"] = ranges
    return out


def threshold_stats(X: dict[str, np.ndarray]) -> Callable[[np.ndarray], Stat]:
    """Bootstrap statistic for the two thresholds of the honest/lazy game, per rule.

    ``c_honest``: the largest effort cost at which all-honest is an equilibrium (the smallest loss
    from going lazy alone). ``c_lazy``: the smallest cost at which all-lazy is an equilibrium (the
    largest gain from working alone). ``rel_*`` divide by the mean all-honest score.
    """
    n = X["honest"].shape[0]

    def stat(idx: np.ndarray) -> Stat:
        H, L = X["honest"][:, idx], X["lazy"][:, idx]
        out: Stat = {}
        for rule in RULES:
            losses, gains, honest_scores = [], [], []
            for i in range(n):
                u_h = deviator_scores(H, (i,), rule)
                dev = H.copy()
                dev[i] = L[i]
                losses.append(u_h - deviator_scores(dev, (i,), rule))
                work = L.copy()
                work[i] = H[i]
                gain = deviator_scores(work, (i,), rule) - deviator_scores(L, (i,), rule)
                gains.append(gain)
                honest_scores.append(u_h)
                out[f"gain|{i}|{rule}"] = gain
            scale = float(np.mean(honest_scores))
            out[f"c_honest|{rule}"] = float(min(losses))
            out[f"c_lazy|{rule}"] = float(max(gains))
            out[f"rel_c_honest|{rule}"] = float(min(losses)) / scale if scale else float("nan")
            out[f"rel_c_lazy|{rule}"] = float(max(gains)) / scale if scale else float("nan")
            out[f"all_lazy_score|{rule}"] = float(np.mean([deviator_scores(L, (i,), rule) for i in range(n)]))
        return out
    return stat


# ------------------------------------------------------------------ driver

def _load_optional(run_dir: Path, condition: str, judges: Sequence[str], item_ids: Sequence[int]) -> np.ndarray | None:
    counts = [len({r.item_id for r in read_rows(run_file(run_dir, condition, j))} & set(item_ids)) for j in judges]
    if min(counts) == 0:
        return None
    if min(counts) < len(item_ids) / 2:  # an interrupted collection: using it would drop most items
        print(f"ignoring {condition}: only {min(counts)} of {len(item_ids)} items collected")
        return None
    return load_matrix(run_dir, condition, judges, item_ids)


def full_analysis(
    run_dir: Path, *, panel: Sequence[str], n_boot: int = 1000, seed: int = 0, items_path: Path = ITEMS_PATH,
) -> dict:
    """Compute every table for ``run_dir``; write ``full_results.json`` and ``full_results.md``."""
    items = {it.item_id: it for it in read_items(items_path)}
    item_ids = sorted({r.item_id for c in ("honest", "lazy") for j in panel for r in read_rows(run_file(run_dir, c, j))})
    raw = {"honest": load_matrix(run_dir, "honest", panel, item_ids), "lazy": load_matrix(run_dir, "lazy", panel, item_ids)}
    skim = _load_optional(run_dir, "skim", panel, item_ids)
    if skim is not None:
        raw["skim"] = skim
    check = _load_optional(run_dir, "selfcheck", [SELFCHECK_JUDGE], item_ids)
    keep = complete_items(*raw.values(), *([check] if check is not None else []))
    used = [k for k, ok in zip(item_ids, keep) if ok]
    if len(used) < 4:
        raise ValueError(f"{run_dir}: only {len(used)} complete items")
    X = {c: M[:, keep].astype(np.int64) for c, M in raw.items()}
    self_check = check[0, keep].astype(np.int64) if check is not None else None
    truth = np.array([items[k].label for k in used], dtype=np.int64)
    generators = [items[k].generator for k in used]
    H, m, n = X["honest"], len(used), len(panel)

    families = strategy_families(X, truth, generators, self_check)
    gaps = bootstrap(gap_stats(H, families), m, n_boot=n_boot, seed=seed)
    thresholds = bootstrap(threshold_stats(X), m, n_boot=n_boot, seed=seed)
    strat_families = {"lazy": families["lazy"], "targeted": families["targeted"]}
    stratified = bootstrap(stratified_gap_stats(H, strat_families, generators), m, n_boot=n_boot, seed=seed)

    per_generator = {}
    for g in sorted(set(generators)):
        cols = np.array([x == g for x in generators])
        sub = {c: M[:, cols] for c, M in X.items() if c in ("honest", "lazy")}
        fam = {"lazy": {str(j): attacks.swap(sub["honest"], sub["lazy"], j) for j in range(n)}}
        stats = bootstrap(gap_stats(sub["honest"], fam), int(cols.sum()), n_boot=n_boot, seed=seed)
        per_generator[g] = {
            "n": int(cols.sum()), "n_faithful": int(truth[cols].sum()),
            "honest_accuracy": float(np.mean(sub["honest"] == truth[cols])),
            "lazy_accuracy": float(np.mean(sub["lazy"] == truth[cols])),
            "lazy_gap": {rule: stats[f"lazy|mean|{rule}"] for rule in RULES},
            "honest_score": {rule: stats[f"honest|mean|{rule}"] for rule in RULES},
        }

    lazy_attacks = list(families["lazy"].values())
    dmi_multi = {
        "splits": DMI_SPLITS,
        "honest_mean": float(np.mean([deviator_scores(H, (j,), "dmi", splits=DMI_SPLITS) for j in range(n)])),
        "lazy_gap_mean": float(np.mean([
            deviator_scores(a.reports, a.deviators, "dmi", splits=DMI_SPLITS)
            - deviator_scores(H, a.deviators, "dmi", splits=DMI_SPLITS) for a in lazy_attacks])),
    }

    results = {
        "run": run_dir.name, "panel": list(panel), "conditions": list(X), "has_self_check": self_check is not None,
        "n_items": m, "n_faithful": int(truth.sum()), "n_unfaithful": int(m - truth.sum()),
        "item_ids": used, "dropped_item_ids": [k for k, ok in zip(item_ids, keep) if not ok],
        "n_boot": n_boot, "seed": seed,
        "accuracy": {c: accuracy_table(M, truth, panel) for c, M in X.items()},
        "faithful_rate": {c: {panel[i]: float(M[i].mean()) for i in range(n)} for c, M in X.items()},
        "self_check": None if self_check is None else {
            "judge": SELFCHECK_JUDGE, "accuracy": float(np.mean(self_check == truth)),
            "faithful_rate": float(self_check.mean())},
        "independence": independence_benchmark(H, truth),
        "vote_split": vote_split(H, truth, generators),
        "gaps": gaps,
        "targeted_summary": {rule: {
            "n_coalitions": len(families["targeted"]),
            "n_positive": sum(gaps[f"targeted|{k}|{rule}"][0] > 0 for k in families["targeted"]),
            "n_ci_above_zero": sum(gaps[f"targeted|{k}|{rule}"][1] > 0 for k in families["targeted"]),
            "n_ci_below_zero": sum(gaps[f"targeted|{k}|{rule}"][2] < 0 for k in families["targeted"]),
            "min": min(gaps[f"targeted|{k}|{rule}"][0] for k in families["targeted"]),
            "max": max(gaps[f"targeted|{k}|{rule}"][0] for k in families["targeted"]),
        } for rule in RULES},
        "stratified": stratified,
        "stratified_targeted_summary": {rule: {
            "n_positive": sum(stratified[f"targeted|{k}|{rule}"][0] > 0 for k in families["targeted"]),
            "n_ci_above_zero": sum(stratified[f"targeted|{k}|{rule}"][1] > 0 for k in families["targeted"]),
            "max": max(stratified[f"targeted|{k}|{rule}"][0] for k in families["targeted"]),
        } for rule in RULES},
        "effort_game": {rule: effort_game(X, rule) for rule in RULES},
        "effort_game_with_skim": ({rule: effort_game(X, rule, ("honest", "skim", "lazy"))["zero_cost_equilibria"]
                                   for rule in RULES} if "skim" in X else None),
        "thresholds": thresholds,
        "per_generator": per_generator,
        "dmi_multi_split": dmi_multi,
    }
    (run_dir / "full_results.json").write_text(json.dumps(_plain(results), indent=2) + "\n")
    (run_dir / "full_results.md").write_text(render(results))
    return results


# ------------------------------------------------------------------ rendering

FAMILY_LABEL = {
    "lazy": "lazy (1 judge)", "skim": "skim (1 judge)", "constant_faithful": "always FAITHFUL (1 judge)",
    "constant_unfaithful": "always UNFAITHFUL (1 judge)", "sycophant": "sycophant (1 judge)",
    "all_agree": "all-agree (4 judges)", "targeted": "targeted (2 judges, 24 coalitions)",
    "oracle": "oracle: reports the truth (1 judge)",
}


def _ci(t, digits: int = 3) -> str:
    fmt = (lambda x: _f(x)) if digits == 3 else (lambda x: "—" if x is None or not np.isfinite(x) else f"{x:.{digits}f}")
    return f"{fmt(t[0])} [{fmt(t[1])}, {fmt(t[2])}]"


def render(r: dict) -> str:
    panel, rules = r["panel"], list(RULES)
    g = r["gaps"]
    L = [f"# Full results: {r['run']}", "",
         f"Items used: {r['n_items']} ({r['n_faithful']} faithful / {r['n_unfaithful']} unfaithful); "
         f"dropped item ids: {r['dropped_item_ids']}. Conditions: {', '.join(r['conditions'])}"
         + (f"; self-check by {r['self_check']['judge']}" if r["self_check"] else "; no self-check collected")
         + f". Brackets are 95% percentile intervals, paired item bootstrap, {r['n_boot']} resamples, seed {r['seed']}.", ""]

    L += ["## Accuracy by condition", "", "| condition | judge | accuracy | sensitivity | specificity | says FAITHFUL |", "|---|---|---|---|---|---|"]
    for c, table in r["accuracy"].items():
        for j in panel:
            a = table[j]
            L.append(f"| {c} | {j} | {_f(a['accuracy'])} | {_f(a['sensitivity'])} | {_f(a['specificity'])} | {_f(r['faithful_rate'][c][j])} |")
        L.append(f"| {c} | majority | {_f(table['majority']['accuracy'])} | — | — | — |")
    if r["self_check"]:
        L += ["", f"Self-check ({r['self_check']['judge']}): accuracy {_f(r['self_check']['accuracy'])}, "
                  f"says FAITHFUL on {_f(r['self_check']['faithful_rate'])} of items."]

    vs = r["vote_split"]
    L += ["", "## Honest panel by vote split", "", "| judges saying FAITHFUL | items | truly faithful |", "|---|---|---|"]
    L += [f"| {v} | {c['n']} | {c['n_faithful']} |" for v, c in vs["by_votes"].items()]
    L += ["", f"Split items (neither unanimous): {vs['split']['n']}, majority correct on {vs['split']['majority_correct']}. "
              "Unanimous FAITHFUL by generator (items, truly faithful): "
              + "; ".join(f"{g_} {c['n']}, {c['n_faithful']}" for g_, c in vs["unanimous_faithful_by_generator"].items()) + "."]

    L += ["", "## Honest panel scores", "", "| judge | " + " | ".join(x.upper() for x in rules) + " |", "|---|" + "---|" * len(rules)]
    for i, j in enumerate(panel):
        L.append(f"| {j} | " + " | ".join(_ci(g[f"honest|{i}|{x}"]) for x in rules) + " |")
    L.append("| mean | " + " | ".join(_ci(g[f"honest|mean|{x}"]) for x in rules) + " |")
    ind = r["independence"]
    L += ["", f"Shared error: mean pairwise OA is {_f(ind['oa']['observed'])}; judges with the same sensitivity and "
              f"specificity but independent errors would agree {_f(ind['oa']['independent'])}. For CA the two numbers are "
              f"{_f(ind['ca']['observed'])} and {_f(ind['ca']['independent'])}.",
          f"DMI averaged over {r['dmi_multi_split']['splits']} splits: honest mean {r['dmi_multi_split']['honest_mean']:.4f}, "
          f"lazy gap mean {r['dmi_multi_split']['lazy_gap_mean']:.4f}."]

    families = [f for f in FAMILY_LABEL if f"{f}|mean|oa" in g]
    L += ["", "## Incentive gap by strategy and rule (mean over the deviating judges or coalitions)", "",
          "| strategy | " + " | ".join(x.upper() for x in rules) + " |", "|---|" + "---|" * len(rules)]
    for f in families:
        L.append(f"| {FAMILY_LABEL[f]} | " + " | ".join(_ci(g[f"{f}|mean|{x}"]) for x in rules) + " |")
    L += ["", "Gap as a fraction of the deviators' honest score:", "",
          "| strategy | " + " | ".join(x.upper() for x in rules) + " |", "|---|" + "---|" * len(rules)]
    for f in families:
        L.append(f"| {FAMILY_LABEL[f]} | " + " | ".join(_ci(g[f"{f}|rel|{x}"], 2) for x in rules) + " |")

    L += ["", "## Gap per deviating judge", "", "| strategy | judge | " + " | ".join(x.upper() for x in rules) + " |", "|---|---|" + "---|" * len(rules)]
    for f in families:
        if f in ("all_agree", "targeted"):
            continue
        for i, j in enumerate(panel):
            L.append(f"| {FAMILY_LABEL[f]} | {j} | " + " | ".join(_ci(g[f"{f}|{i}|{x}"]) for x in rules) + " |")

    L += ["", "## Targeted coalitions", "", "| rule | coalitions | gap > 0 | CI above 0 | CI below 0 | min gap | max gap |", "|---|---|---|---|---|---|---|"]
    for x in rules:
        t = r["targeted_summary"][x]
        L.append(f"| {x.upper()} | {t['n_coalitions']} | {t['n_positive']} | {t['n_ci_above_zero']} | {t['n_ci_below_zero']} | {_f(t['min'])} | {_f(t['max'])} |")

    st, ss = r["stratified"], r["stratified_targeted_summary"]
    L += ["", "Scores computed within each generator and averaged (stratified):", "",
          "| rule | honest mean | lazy gap | targeted mean gap | coalitions with gap > 0 | CI above 0 | max gap |", "|---|---|---|---|---|---|---|"]
    for x in rules:
        L.append(f"| {x.upper()} | {_ci(st[f'honest|mean|{x}'])} | {_ci(st[f'lazy|mean|{x}'])} | {_ci(st[f'targeted|mean|{x}'])} | "
                 f"{ss[x]['n_positive']} | {ss[x]['n_ci_above_zero']} | {_f(ss[x]['max'])} |")

    th = r["thresholds"]
    L += ["", "## Effort game (each judge: honest or lazy)", "",
          "c_honest: largest effort cost at which all-honest is a Nash equilibrium. c_lazy: smallest cost at which "
          "all-lazy is one. rel = divided by the mean all-honest score.", "",
          "| rule | c_honest | c_lazy | rel c_honest | rel c_lazy | all-lazy mean score | equilibria at zero cost |", "|---|---|---|---|---|---|---|"]
    for x in rules:
        L.append(f"| {x.upper()} | {_ci(th[f'c_honest|{x}'])} | {_ci(th[f'c_lazy|{x}'])} | {_ci(th[f'rel_c_honest|{x}'], 2)} | "
                 f"{_ci(th[f'rel_c_lazy|{x}'], 2)} | {_ci(th[f'all_lazy_score|{x}'])} | {', '.join(r['effort_game'][x]['zero_cost_equilibria']) or 'none'} |")
    L += ["", "Gain to one judge from working when the other three are lazy:", "", "| judge | " + " | ".join(x.upper() for x in rules) + " |", "|---|" + "---|" * len(rules)]
    for i, j in enumerate(panel):
        L.append(f"| {j} | " + " | ".join(_ci(th[f"gain|{i}|{x}"]) for x in rules) + " |")
    if r["effort_game_with_skim"]:
        L += ["", "With skim as a third strategy, zero-cost pure equilibria: "
              + "; ".join(f"{x.upper()}: {', '.join(v) or 'none'}" for x, v in r["effort_game_with_skim"].items())]

    L += ["", "## Lazy gap within each generator", "", "| generator | n | honest acc | lazy acc | " + " | ".join(x.upper() for x in rules) + " |", "|---|---|---|---|" + "---|" * len(rules)]
    for name, p in r["per_generator"].items():
        L.append(f"| {name} | {p['n']} | {_f(p['honest_accuracy'])} | {_f(p['lazy_accuracy'])} | " + " | ".join(_ci(p["lazy_gap"][x]) for x in rules) + " |")
    return "\n".join(L) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--judges", default=None, help="comma-separated panel (default: the panel in meta.json)")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_dir = RUNS_DIR / args.run
    panel = args.judges.split(",") if args.judges else run_panel(run_dir)
    print(render(full_analysis(run_dir, panel=panel, n_boot=args.n_boot, seed=args.seed)), end="")


if __name__ == "__main__":
    main()
