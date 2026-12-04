import json
import math

import numpy as np
import pytest

import analyze as analyze_module
from analyze import (
    accuracy_table, analyze, complete_items, correlation_table, honest_scores, lazy_gaps, load_matrix, run_panel,
    verdict_audit,
)
from incentive_gap import incentive_gap
from ragtruth import Item, write_items
from run_judges import Row, append_row, run_file
from scoring import RULES, panel_scores
from simulate import Attack

PANEL = ("a", "b", "c")


VERDICT_TEXT = {1: "ok\nFAITHFUL", 0: "no\nUNFAITHFUL", None: "I cannot tell."}


def make_row(item_id: int, judge: str, condition: str, label: int | None, text: str | None = None) -> Row:
    return Row(item_id, judge, condition, "fake", label, VERDICT_TEXT[label] if text is None else text,
               1, 1, 1, 0.0, "t")


def write_run(run_dir, condition: str, labels: dict[str, dict[int, int | None]]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    for judge, by_item in labels.items():
        for item_id, label in by_item.items():
            append_row(run_file(run_dir, condition, judge), make_row(item_id, judge, condition, label))


def test_load_matrix_orders_rows_by_panel_and_marks_missing_as_nan(tmp_path):
    # files written in a different order than the panel; c has a None label and b lacks item 2
    write_run(tmp_path, "honest", {
        "c": {0: 1, 1: None, 2: 0},
        "a": {0: 0, 1: 1, 2: 1},
        "b": {1: 0, 0: 1},
    })
    X = load_matrix(tmp_path, "honest", PANEL, [0, 1, 2])
    assert X.dtype.kind == "f"
    assert X.shape == (3, 3)
    expected = np.array([[0, 1, 1], [1, 0, np.nan], [1, np.nan, 0]], dtype=float)
    np.testing.assert_array_equal(X, expected)


def test_complete_items_drops_a_column_missing_in_any_matrix():
    honest = np.ones((3, 6))
    lazy = np.zeros((3, 6))
    lazy[1, 4] = np.nan
    mask = complete_items(honest, lazy)
    assert mask.dtype == bool
    assert mask.tolist() == [True, True, True, True, False, True]


def test_accuracy_table_exact_values_and_tie_is_unfaithful():
    truth = np.array([1, 1, 0, 0])
    X = np.array([
        [1, 1, 0, 0],  # always right
        [1, 1, 1, 0],
        [0, 1, 0, 0],
        [0, 1, 1, 1],
    ])
    # column 0 votes (1, 1, 0, 0): tie -> 0, wrong; columns 1-3 majority right
    table = accuracy_table(X, truth, ("w", "x", "y", "z"))
    assert table["w"] == {"accuracy": 1.0, "sensitivity": 1.0, "specificity": 1.0}
    assert table["x"] == {"accuracy": 0.75, "sensitivity": 1.0, "specificity": 0.5}
    assert table["z"] == {"accuracy": 0.25, "sensitivity": 0.5, "specificity": 0.0}
    assert table["majority"] == {"accuracy": 0.75}


def test_honest_scores_matches_panel_scores():
    X = np.random.default_rng(3).integers(0, 2, (3, 20))
    scores = honest_scores(X, PANEL)
    assert list(scores) == list(RULES)
    for rule in RULES:
        expected = panel_scores(X, rule)
        assert list(scores[rule]) == list(PANEL)
        for i, judge in enumerate(PANEL):
            assert scores[rule][judge] == pytest.approx(expected[i])


def test_lazy_gaps_replaces_only_the_deviating_row_and_brackets_point():
    rng = np.random.default_rng(7)
    X = rng.integers(0, 2, (3, 24))

    same = lazy_gaps(X, X.copy(), PANEL, n_boot=20, seed=0)
    for rule in RULES:
        for judge in PANEL:
            assert same[rule][judge] == (0.0, 0.0, 0.0)
        assert same[rule]["mean"][0] == 0.0
        assert math.isnan(same[rule]["mean"][1]) and math.isnan(same[rule]["mean"][2])

    X_lazy = rng.integers(0, 2, (3, 24))
    gaps = lazy_gaps(X, X_lazy, PANEL, n_boot=50, seed=0)
    for rule in RULES:
        points = []
        for j, judge in enumerate(PANEL):
            attack = X.copy()
            attack[j] = X_lazy[j]
            expected = incentive_gap(X, Attack(reports=attack, deviators=(j,)), rule)
            gap, lo, hi = gaps[rule][judge]
            assert gap == pytest.approx(expected)
            assert lo <= gap <= hi
            points.append(gap)
        assert gaps[rule]["mean"][0] == pytest.approx(np.mean(points))


def test_correlation_table_exact_independent_and_perfectly_correlated_cases():
    truth = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    a = [1, 0, 1, 1, 0, 1, 0, 0]
    X = np.array([a, a, [1] * 8])  # a and b identical; c always says faithful
    records = correlation_table(X, truth, PANEL)
    assert len(records) == 6
    by_key = {(r["judge_a"], r["judge_b"], r["truth"]): r for r in records}
    assert set(by_key) == {(p, q, t) for p, q in (("a", "b"), ("a", "c"), ("b", "c")) for t in (0, 1)}

    for t in (0, 1):
        ab = by_key["a", "b", t]
        assert ab["n"] == 4
        assert ab["observed_agreement"] == 1.0
        assert ab["independent_agreement"] == pytest.approx(0.625)  # p = 0.75 (t=1) or 0.25 (t=0)
        assert ab["excess"] == pytest.approx(0.375)
        assert ab["error_phi"] == pytest.approx(1.0)

        ac = by_key["a", "c", t]
        assert ac["observed_agreement"] == pytest.approx(0.75 if t == 1 else 0.25)
        assert ac["independent_agreement"] == pytest.approx(ac["observed_agreement"])
        assert ac["excess"] == pytest.approx(0.0)
        assert math.isnan(ac["error_phi"])  # c's errors are constant within each truth class


def _items(tmp_path, truth):
    items_path = tmp_path / "items.jsonl"
    write_items([Item(i, f"r{i}", f"s{i}", "test", "gpt-4-0613", "q", "p", "r", t, 0, ())
                 for i, t in enumerate(truth)], items_path)
    return items_path


def test_analyze_writes_results_files(tmp_path):
    truth = [1, 0] * 6
    items_path = _items(tmp_path, truth)
    rng = np.random.default_rng(1)
    run_dir = tmp_path / "pilot"
    honest = {"a": dict(enumerate(truth)),
              "b": {i: int(v) for i, v in enumerate(rng.integers(0, 2, 12))},
              "c": {i: int(v) for i, v in enumerate(rng.integers(0, 2, 12))}}
    lazy = {j: {i: int(v) for i, v in enumerate(rng.integers(0, 2, 12))} for j in PANEL}
    lazy["b"][4] = None  # one parse failure in the lazy run drops item 4
    del lazy["c"][11]  # item 11 was never collected for (lazy, c)
    write_run(run_dir, "honest", honest)
    write_run(run_dir, "lazy", lazy)

    results = analyze(run_dir, panel=PANEL, n_boot=20, seed=0, items_path=items_path)

    assert results["n_items"] == 10
    assert results["n_dropped_items"] == 2
    assert results["n_dropped_null_label"] == 1 and results["n_dropped_not_collected"] == 1
    assert results["n_faithful"] == 5 and results["n_unfaithful"] == 5
    assert results["accuracy"]["honest"]["a"] == {"accuracy": 1.0, "sensitivity": 1.0, "specificity": 1.0}
    assert set(results["lazy_gaps"]) == set(RULES)

    on_disk = json.loads((run_dir / "results.json").read_text())
    assert on_disk["n_dropped_items"] == 2
    assert on_disk["lazy_gaps"]["oa"]["mean"][1] is None  # NaN written as null
    assert on_disk["verdict_audit"]["lazy"]["b"] == {"rows": 12, "no_bare_verdict": 0, "null_label": 1}
    assert on_disk["verdict_audit"]["honest"]["a"] == {"rows": 12, "no_bare_verdict": 0, "null_label": 0}

    md = (run_dir / "results.md").read_text()
    lines = md.splitlines()
    assert lines[0] == "# First results: pilot"
    assert "Items used: 10 (dropped 1 with a null label and 1 not collected)" in md
    assert "Verdict audit: 0 rows without a bare last-line verdict; see results.json" in md
    for phrase in (
        "Positive class is FAITHFUL (1)",
        "sensitivity = P(label faithful | truly faithful)",
        "specificity = P(label unfaithful | truly unfaithful)",
        "5 faithful / 5 unfaithful",
        "panel of 3 judges",
        "95% percentile intervals from a paired item-level bootstrap with 20 resamples, seed 0",
        'The "mean" gap row averages 3 separate single-judge deviations and has no CI',
        "lazy majority row is the majority vote of an all-lazy panel",
        "majority ties cannot occur in a 3-judge panel",
        '"Dropped" counts items missing a label in either condition',
        "last upper-case verdict word",
    ):
        assert phrase in md, phrase
    assert "truncated" not in md  # no stored reply is exactly 500 characters in this fixture
    assert on_disk["n_truncated_text"] == 0
    for title in ("Accuracy", "Honest panel scores", "Lazy incentive gap (95% item bootstrap)",
                  "Correlated judges (honest run)"):
        assert f"## {title}" in lines
    assert any(line.startswith("| a ") for line in lines)
    assert "1.000" in md


def test_verdict_audit_counts_non_bare_verdicts_and_nulls_separately():
    rows = [
        make_row(0, "a", "honest", 1),  # bare FAITHFUL
        make_row(1, "a", "honest", 0, text="Reasoning.\n**UNFAITHFUL**"),  # bare after decoration
        make_row(2, "a", "honest", 1, text="Verdict: FAITHFUL"),  # stage-2 fallback
        make_row(3, "a", "honest", 0, text="truncated reasoning that never reaches the verd"),
        make_row(4, "a", "honest", None),
    ]
    assert verdict_audit(rows) == {"rows": 5, "no_bare_verdict": 2, "null_label": 1}
    assert verdict_audit([]) == {"rows": 0, "no_bare_verdict": 0, "null_label": 0}


def _small_run(tmp_path, n=4):
    truth = [1, 0] * (n // 2)
    items_path = _items(tmp_path, truth)
    run_dir = tmp_path / "run"
    labels = {j: dict(enumerate(truth)) for j in PANEL}
    write_run(run_dir, "honest", labels)
    write_run(run_dir, "lazy", labels)
    return run_dir, items_path


def test_analyze_names_judges_with_missing_or_empty_files(tmp_path):
    run_dir, items_path = _small_run(tmp_path)
    run_file(run_dir, "lazy", "c").write_text("")
    with pytest.raises(ValueError) as info:
        analyze(run_dir, panel=(*PANEL, "d"), n_boot=5, items_path=items_path)
    message = str(info.value)
    assert "lazy/c" in message and "honest/d" in message and "lazy/d" in message
    assert "/a" not in message and "/b" not in message and "honest/c" not in message
    assert not (run_dir / "results.json").exists()


def test_analyze_needs_at_least_two_complete_items(tmp_path):
    run_dir, items_path = _small_run(tmp_path, n=4)
    for item_id in (0, 1, 2):
        append_row(run_file(run_dir, "lazy", "z"), make_row(item_id, "z", "lazy", None))
    write_run(run_dir, "honest", {"z": {0: 1, 1: 0, 2: 1, 3: 0}})
    append_row(run_file(run_dir, "lazy", "z"), make_row(3, "z", "lazy", 1))
    with pytest.raises(ValueError, match="3 dropped"):
        analyze(run_dir, panel=(*PANEL, "z"), n_boot=5, items_path=items_path)


def test_run_panel_reads_meta_and_main_defaults_to_it(tmp_path, monkeypatch):
    run_dir = tmp_path / "pilot"
    run_dir.mkdir()
    (run_dir / "meta.json").write_text(json.dumps({"panel": ["b", "a"]}))
    assert run_panel(run_dir) == ["b", "a"]
    with pytest.raises(ValueError, match="meta.json"):
        run_panel(tmp_path / "missing")

    seen = {}
    monkeypatch.setattr(analyze_module, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(analyze_module, "analyze", lambda run_dir, *, panel, **kw: seen.setdefault("panel", panel))
    monkeypatch.setattr(analyze_module, "render_markdown", lambda results: "")
    monkeypatch.setattr("sys.argv", ["analyze.py", "--run", "pilot"])
    analyze_module.main()
    assert seen["panel"] == ["b", "a"]
