import json

import numpy as np
import pytest

import attacks
from full_analysis import (
    bootstrap, deviator_scores, effort_game, full_analysis, gap_stats, independence_benchmark, threshold_stats,
)
from incentive_gap import bootstrap_gap
from ragtruth import Item, write_items
from scoring import RULES, panel_scores
from simulate import honest, lazy, make_world
from tests.test_analyze import write_run

W = make_world(4, 120, sensitivity=0.85, specificity=0.8, seed=3)
H = honest(W).reports
LAZY = np.stack([lazy(W, j, accuracy=0.55, seed=10 + j).reports[j] for j in range(4)])


@pytest.mark.parametrize("rule", list(RULES))
def test_deviator_scores_matches_panel_scores(rule):
    assert deviator_scores(H, (1, 3), rule) == pytest.approx(panel_scores(H, rule)[[1, 3]].mean())


@pytest.mark.parametrize("rule", list(RULES))
def test_bootstrap_reproduces_bootstrap_gap_for_one_attack(rule):
    attack = attacks.swap(H, LAZY, 2)
    stats = bootstrap(gap_stats(H, {"lazy": {"2": attack}}), H.shape[1], n_boot=40, seed=5)
    assert stats[f"lazy|2|{rule}"] == pytest.approx(bootstrap_gap(H, attack, rule, n_boot=40, seed=5))
    assert stats[f"lazy|mean|{rule}"][0] == pytest.approx(stats[f"lazy|2|{rule}"][0])


def test_relative_gap_of_a_constant_report_is_minus_one_under_ca():
    stats = bootstrap(gap_stats(H, {"const": {"0": attacks.constant(H, [0], 1)}}), H.shape[1], n_boot=10, seed=0)
    assert stats["const|rel|ca"] == pytest.approx((-1.0, -1.0, -1.0))


def test_independence_benchmark_matches_observed_for_independent_judges():
    big = make_world(4, 40_000, sensitivity=0.8, specificity=0.7, seed=1)
    bench = independence_benchmark(honest(big).reports, big.truth)
    assert bench["oa"]["observed"] == pytest.approx(bench["oa"]["independent"], abs=0.01)
    assert bench["ca"]["observed"] == pytest.approx(bench["ca"]["independent"], abs=0.01)


def test_independence_benchmark_flags_shared_errors():
    truth = W.truth
    shared = np.where(np.random.default_rng(0).random(len(truth)) < 0.75, truth, 1 - truth)
    copies = np.stack([shared] * 4)  # four judges making exactly the same mistakes
    bench = independence_benchmark(copies, truth)
    assert bench["oa"]["observed"] == 1.0
    assert bench["oa"]["independent"] < 0.7


@pytest.mark.parametrize("rule", list(RULES))
def test_effort_game_all_honest_is_the_zero_cost_equilibrium_and_cost_ranges_are_consistent(rule):
    X = {"honest": H, "lazy": LAZY}
    game = effort_game(X, rule)
    assert len(game["payoffs"]) == 16
    assert "honest/honest/honest/honest" in game["zero_cost_equilibria"]
    lo, hi = game["cost_range"]["honest/honest/honest/honest"]
    assert lo == -np.inf and hi > 0
    stats = threshold_stats(X)(np.arange(H.shape[1]))
    assert stats[f"c_honest|{rule}"] == pytest.approx(hi)
    assert stats[f"c_lazy|{rule}"] == pytest.approx(game["cost_range"]["lazy/lazy/lazy/lazy"][0])


def test_effort_game_with_three_strategies_has_81_profiles():
    game = effort_game({"honest": H, "lazy": LAZY, "skim": LAZY}, "oa", ("honest", "skim", "lazy"))
    assert len(game["payoffs"]) == 81 and "cost_range" not in game


def _items(m: int) -> list[Item]:
    gens = ("g0", "g1")
    return [Item(k, str(k), str(k), "train", gens[k % 2], "q", "passage 1:p", "a", int(W.truth[k]), 0, ()) for k in range(m)]


def test_full_analysis_end_to_end_with_optional_conditions(tmp_path):
    m, panel = 40, ("haiku", "gpt5mini", "gemini", "gpt41mini")
    items_path = tmp_path / "items.jsonl"
    write_items(_items(m), items_path)
    run_dir = tmp_path / "run"
    write_run(run_dir, "honest", {j: {k: int(H[i, k]) for k in range(m)} for i, j in enumerate(panel)})
    write_run(run_dir, "lazy", {j: {k: int(LAZY[i, k]) for k in range(m)} for i, j in enumerate(panel)})

    base = full_analysis(run_dir, panel=panel, n_boot=20, items_path=items_path)
    assert base["conditions"] == ["honest", "lazy"] and not base["has_self_check"]
    assert "skim|mean|oa" not in base["gaps"] and "sycophant|mean|oa" not in base["gaps"]
    assert base["gaps"]["all_agree|mean|oa"][0] > 0
    assert base["targeted_summary"]["ca"]["n_coalitions"] == 6 * 2
    assert set(base["per_generator"]) == {"g0", "g1"}
    # two judges reporting a constant on one generator: within that stratum their mutual CA term is 0
    assert base["stratified_targeted_summary"]["ca"]["max"] <= base["targeted_summary"]["ca"]["max"] + 1e-9

    # skim for every judge and a self-check that misses item 0: both are picked up, item 0 is dropped
    write_run(run_dir, "skim", {j: {k: int(LAZY[i, k]) for k in range(m)} for i, j in enumerate(panel)})
    write_run(run_dir, "selfcheck", {"gpt41mini": {k: 1 for k in range(1, m)}})
    more = full_analysis(run_dir, panel=panel, n_boot=20, items_path=items_path)
    assert more["conditions"] == ["honest", "lazy", "skim"] and more["has_self_check"]
    assert more["n_items"] == m - 1 and more["dropped_item_ids"] == [0]
    assert more["self_check"]["faithful_rate"] == 1.0
    # copying an always-FAITHFUL self-check is the constant report
    assert more["gaps"]["sycophant|mean|ca"][0] == pytest.approx(more["gaps"]["constant_faithful|mean|ca"][0])
    written = json.loads((run_dir / "full_results.json").read_text())
    assert written["n_items"] == m - 1
    assert "## Effort game" in (run_dir / "full_results.md").read_text()


def test_vote_split_counts_items_by_number_of_faithful_votes():
    from full_analysis import vote_split
    H = np.array([[1, 1, 0, 0, 1], [1, 1, 0, 1, 0], [1, 1, 0, 0, 0], [1, 1, 0, 0, 0]])
    truth = np.array([1, 0, 0, 1, 1])
    out = vote_split(H, truth, ["a", "b", "a", "a", "b"])
    assert out["by_votes"]["4"] == {"n": 2, "n_faithful": 1}
    assert out["by_votes"]["0"] == {"n": 1, "n_faithful": 0}
    assert out["split"] == {"n": 2, "majority_correct": 0}
    assert out["unanimous_faithful_by_generator"] == {"a": {"n": 1, "n_faithful": 1}, "b": {"n": 1, "n_faithful": 0}}
