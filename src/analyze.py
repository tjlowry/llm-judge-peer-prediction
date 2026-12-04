"""First results from a collected judge run: accuracy, honest scores, lazy gap, correlated judges.

Design: ``prep/2026-11-06-judges-design.md`` ("Missing labels", "First results"). Reads the
honest and lazy JSONL files of ``data/runs/<run>/`` for the run's panel (``meta.json`` unless
``--judges`` is given), drops every item with a missing label in either condition, and writes
``results.json`` (numbers) and ``results.md`` (legend and tables).
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

import numpy as np

from incentive_gap import bootstrap_gap
from ragtruth import DATA_DIR, read_items
from judges import bare_verdict
from run_judges import RUNS_DIR, Row, read_rows, run_file
from scoring import RULES, panel_scores
from simulate import Attack

ITEMS_PATH = DATA_DIR / "ragtruth_160.jsonl"
NAN = float("nan")
CONDITIONS = ("honest", "lazy")


def run_panel(run_dir: Path) -> list[str]:
    """The panel recorded in ``run_dir / "meta.json"``."""
    path = run_dir / "meta.json"
    if not path.exists():
        raise ValueError(f"{path} not found; pass --judges explicitly")
    return list(json.loads(path.read_text())["panel"])


def verdict_audit(rows: Sequence[Row]) -> dict[str, int]:
    """How many labelled rows did not come from a bare last-line verdict (stage 1 of the parser,
    recomputed on the stored text), and how many rows have a null label."""
    return {
        "rows": len(rows),
        "no_bare_verdict": sum(r.label is not None and bare_verdict(r.text) != r.label for r in rows),
        "null_label": sum(r.label is None for r in rows),
    }


def load_matrix(run_dir: Path, condition: str, panel: Sequence[str], item_ids: Sequence[int]) -> np.ndarray:
    """``(len(panel), len(item_ids))`` float labels in panel order; NaN for no row or a ``None`` label."""
    column = {item_id: k for k, item_id in enumerate(item_ids)}
    X = np.full((len(panel), len(item_ids)), np.nan)
    for i, judge in enumerate(panel):
        for row in read_rows(run_file(run_dir, condition, judge)):
            if row.item_id in column and row.label is not None:
                X[i, column[row.item_id]] = row.label
    return X


def complete_items(*matrices: np.ndarray) -> np.ndarray:
    """Boolean mask of the columns with no NaN in any of ``matrices``."""
    return np.logical_and.reduce([~np.isnan(M).any(axis=0) for M in matrices])


def _mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if len(values) else NAN


def majority_vote(X: np.ndarray) -> np.ndarray:
    """Per-item majority label; a tie counts as 0 (unfaithful), the conservative call."""
    return (2 * np.sum(X, axis=0) > X.shape[0]).astype(np.int64)


def accuracy_table(X: np.ndarray, truth: np.ndarray, panel: Sequence[str]) -> dict[str, dict[str, float]]:
    """Per-judge accuracy, sensitivity (faithful caught) and specificity, plus majority-vote accuracy."""
    pos, neg = truth == 1, truth == 0
    table: dict[str, dict[str, float]] = {}
    for i, judge in enumerate(panel):
        x = X[i]
        table[judge] = {
            "accuracy": _mean(x == truth),
            "sensitivity": _mean(x[pos] == 1),
            "specificity": _mean(x[neg] == 0),
        }
    table["majority"] = {"accuracy": _mean(majority_vote(X) == truth)}
    return table


def honest_scores(X: np.ndarray, panel: Sequence[str]) -> dict[str, dict[str, float]]:
    """rule -> judge -> mean peer-prediction score of the honest panel."""
    out: dict[str, dict[str, float]] = {}
    for rule in RULES:
        scores = panel_scores(X, rule)
        out[rule] = {judge: float(scores[i]) for i, judge in enumerate(panel)}
    return out


def lazy_gaps(
    X_honest: np.ndarray, X_lazy: np.ndarray, panel: Sequence[str], *, n_boot: int = 1000, seed: int = 0,
) -> dict[str, dict[str, tuple[float, float, float]]]:
    """rule -> judge -> ``(gap, lo, hi)`` for judge ``j`` alone going lazy, plus ``"mean"`` (point only)."""
    out: dict[str, dict[str, tuple[float, float, float]]] = {}
    for rule in RULES:
        per_judge: dict[str, tuple[float, float, float]] = {}
        for j, judge in enumerate(panel):
            reports = X_honest.copy()
            reports[j] = X_lazy[j]
            gap, lo, hi = bootstrap_gap(X_honest, Attack(reports=reports, deviators=(j,)), rule,
                                        n_boot=n_boot, seed=seed)
            per_judge[judge] = (float(gap), float(lo), float(hi))
        per_judge["mean"] = (float(np.mean([g for g, _, _ in per_judge.values()])), NAN, NAN)
        out[rule] = per_judge
    return out


def _phi(u: np.ndarray, v: np.ndarray) -> float:
    """Pearson correlation of two indicator vectors; NaN if either is constant (or empty)."""
    if len(u) == 0 or np.all(u == u[0]) or np.all(v == v[0]):
        return NAN
    return float(np.corrcoef(u, v)[0, 1])


def correlation_table(X: np.ndarray, truth: np.ndarray, panel: Sequence[str]) -> list[dict]:
    """Per pair and truth value: observed vs conditionally-independent agreement, and error phi."""
    records: list[dict] = []
    for i, j in combinations(range(len(panel)), 2):
        for t in (0, 1):
            cols = truth == t
            xi, xj = X[i, cols], X[j, cols]
            p_i, p_j = _mean(xi == 1), _mean(xj == 1)
            observed = _mean(xi == xj)
            independent = p_i * p_j + (1 - p_i) * (1 - p_j)
            records.append({
                "judge_a": panel[i], "judge_b": panel[j], "truth": t, "n": int(cols.sum()),
                "observed_agreement": observed,
                "independent_agreement": independent,
                "excess": observed - independent,
                "error_phi": _phi((xi != t).astype(np.int64), (xj != t).astype(np.int64)),
            })
    return records


def analyze(
    run_dir: Path, *, panel: Sequence[str], n_boot: int = 1000, seed: int = 0, items_path: Path = ITEMS_PATH,
) -> dict:
    """Compute every first-results table for ``run_dir``; write ``results.json`` and ``results.md``.

    Raises ``ValueError`` if any judge's honest or lazy file is missing or empty, or if fewer than
    two items have a label from every judge in both conditions.
    """
    rows = {(c, judge): read_rows(run_file(run_dir, c, judge)) for c in CONDITIONS for judge in panel}
    missing = [f"{c}/{judge}" for (c, judge), rs in rows.items() if not rs]
    if missing:
        raise ValueError(f"{run_dir}: no rows (missing or empty file) for {', '.join(missing)}")
    item_ids = sorted({r.item_id for rs in rows.values() for r in rs})
    collected = set.intersection(*({r.item_id for r in rs} for rs in rows.values()))
    labels = {it.item_id: it.label for it in read_items(items_path)}
    honest = load_matrix(run_dir, "honest", panel, item_ids)
    lazy = load_matrix(run_dir, "lazy", panel, item_ids)
    keep = complete_items(honest, lazy)
    used = [k for k, ok in zip(item_ids, keep) if ok]
    dropped = [k for k, ok in zip(item_ids, keep) if not ok]
    if len(used) < 2:
        raise ValueError(f"{run_dir}: only {len(used)} complete item(s) ({len(dropped)} dropped of "
                         f"{len(item_ids)}); need at least 2")
    truth = np.array([labels[k] for k in used], dtype=np.int64)
    X_honest, X_lazy = honest[:, keep].astype(np.int64), lazy[:, keep].astype(np.int64)

    results = {
        "run": run_dir.name,
        "panel": list(panel),
        "n_items": len(used),
        "n_faithful": int(truth.sum()),
        "n_unfaithful": int(len(truth) - truth.sum()),
        "n_dropped_items": len(dropped),
        "n_dropped_null_label": sum(k in collected for k in dropped),
        "n_dropped_not_collected": sum(k not in collected for k in dropped),
        "item_ids": used,
        "dropped_item_ids": dropped,
        "n_boot": n_boot,
        "seed": seed,
        "verdict_audit": {c: {judge: verdict_audit(rows[c, judge]) for judge in panel} for c in CONDITIONS},
        # The pilot's honest rows stored replies cut to 500 characters, which left many without their
        # verdict line. A stored text of exactly that length that the audit flags is the signature.
        "n_truncated_text": sum(len(r.text) == 500 and r.label is not None and bare_verdict(r.text) != r.label
                                for c in CONDITIONS for j in panel for r in rows[c, j]),
        "accuracy": {"honest": accuracy_table(X_honest, truth, panel), "lazy": accuracy_table(X_lazy, truth, panel)},
        "honest_scores": honest_scores(X_honest, panel),
        "lazy_gaps": lazy_gaps(X_honest, X_lazy, panel, n_boot=n_boot, seed=seed),
        "correlation": correlation_table(X_honest, truth, panel),
    }
    (run_dir / "results.json").write_text(json.dumps(_plain(results), indent=2) + "\n")
    (run_dir / "results.md").write_text(render_markdown(results))
    return results


def _plain(obj):
    """JSON-safe copy: numpy scalars to Python, tuples to lists, non-finite floats to ``None``."""
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return obj


def _f(x) -> str:
    """3 decimals; ``—`` for NaN/None; no ``-0.000``."""
    if x is None or not math.isfinite(x):
        return "—"
    text = f"{x:.3f}"
    return "0.000" if text == "-0.000" else text


def render_markdown(results: dict) -> str:
    """Legend plus the four first-results tables as markdown (accepts the dict before or after a JSON round trip)."""
    panel = results["panel"]
    acc_h, acc_l = results["accuracy"]["honest"], results["accuracy"]["lazy"]
    rules = list(results["honest_scores"])
    n_unbare = sum(a["no_bare_verdict"] for by_judge in results["verdict_audit"].values()
                   for a in by_judge.values())
    n_trunc = results.get("n_truncated_text", 0)
    legend = (
        "Positive class is FAITHFUL (1), so sensitivity = P(label faithful | truly faithful) and "
        "specificity = P(label unfaithful | truly unfaithful). "
        f"Items used: {results['n_faithful']} faithful / {results['n_unfaithful']} unfaithful; "
        f"panel of {len(panel)} judges ({', '.join(panel)}). "
        "Gap CIs are 95% percentile intervals from a paired item-level bootstrap with "
        f"{results['n_boot']} resamples, seed {results['seed']}. "
        f'The "mean" gap row averages {len(panel)} separate single-judge deviations and has no CI. '
        "The lazy majority row is the majority vote of an all-lazy panel; "
        + (f"majority ties ({len(panel) // 2}–{len(panel) // 2} in a {len(panel)}-judge panel) count as unfaithful. "
           if len(panel) % 2 == 0 else f"majority ties cannot occur in a {len(panel)}-judge panel. ")
        +         '"Dropped" counts items missing a label in either condition: a null label (never parsed), '
        "or not collected (the item id is present for some judge/condition but absent for another). "
        "The verdict audit counts labelled rows whose stored text does not end in a bare FAITHFUL/UNFAITHFUL "
        "line; labels were parsed from the full reply at call time (the fallback takes the last upper-case "
        "verdict word)."
        + (f" {n_trunc} of the flagged rows store a reply truncated to 500 characters (the honest pilot "
           "rows), so the verdict was parsed from text that is no longer stored." if n_trunc else "")
    )
    lines = [
        f"# First results: {results['run']}",
        "",
        f"Items used: {results['n_items']} (dropped {results['n_dropped_null_label']} with a null label "
        f"and {results['n_dropped_not_collected']} not collected)",
        "",
        f"Verdict audit: {n_unbare} rows without a bare last-line verdict; see results.json",
        "",
        legend,
        "",
        "## Accuracy",
        "",
        "| judge | honest acc | honest sens | honest spec | lazy acc | lazy sens | lazy spec |",
        "|---|---|---|---|---|---|---|",
    ]
    keys = ("accuracy", "sensitivity", "specificity")
    for judge in panel:
        cells = [_f(acc_h[judge][k]) for k in keys] + [_f(acc_l[judge][k]) for k in keys]
        lines.append(f"| {judge} | " + " | ".join(cells) + " |")
    lines.append(f"| majority (tie = unfaithful) | {_f(acc_h['majority']['accuracy'])} | — | — | "
                 f"{_f(acc_l['majority']['accuracy'])} | — | — |")

    lines += ["", "## Honest panel scores", "", "| judge | " + " | ".join(r.upper() for r in rules) + " |",
              "|---|" + "---|" * len(rules)]
    for judge in panel:
        lines.append(f"| {judge} | " + " | ".join(_f(results["honest_scores"][r][judge]) for r in rules) + " |")

    gaps = results["lazy_gaps"]
    lines += ["", "## Lazy incentive gap (95% item bootstrap)", "",
              "| judge | " + " | ".join(r.upper() for r in rules) + " |", "|---|" + "---|" * len(rules)]
    for judge in panel:
        cells = [f"{_f(gaps[r][judge][0])} [{_f(gaps[r][judge][1])}, {_f(gaps[r][judge][2])}]" for r in rules]
        lines.append(f"| {judge} | " + " | ".join(cells) + " |")
    lines.append("| mean | " + " | ".join(_f(gaps[r]["mean"][0]) for r in rules) + " |")

    lines += ["", "## Correlated judges (honest run)", "",
              "| judge a | judge b | truth | n | observed | independent | excess | error phi |",
              "|---|---|---|---|---|---|---|---|"]
    for rec in results["correlation"]:
        lines.append(f"| {rec['judge_a']} | {rec['judge_b']} | {rec['truth']} | {rec['n']} | "
                     f"{_f(rec['observed_agreement'])} | {_f(rec['independent_agreement'])} | "
                     f"{_f(rec['excess'])} | {_f(rec['error_phi'])} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="run name; reads and writes data/runs/<run>/")
    parser.add_argument("--judges", default=None, help="comma-separated panel (default: the panel in meta.json)")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run_dir = RUNS_DIR / args.run
    panel = args.judges.split(",") if args.judges else run_panel(run_dir)
    results = analyze(run_dir, panel=panel, n_boot=args.n_boot, seed=args.seed)
    print(render_markdown(results), end="")


if __name__ == "__main__":
    main()
