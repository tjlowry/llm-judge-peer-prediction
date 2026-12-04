import hashlib
import json
import sys

import pytest

import judges
import run_judges
from judges import BudgetExceeded, Completion
from ragtruth import Item, write_items
from pathlib import Path

from run_judges import (
    Row, append_row, judge_item, parse_slice, print_summary, read_rows, run_all, run_condition, run_file, write_meta,
)


def make_item(i: int) -> Item:
    return Item(i, f"r{i}", f"s{i}", "test", "gpt-4-0613", f"q{i}", f"p{i}", f"a{i}", 1, 0, ())


def completion(text: str) -> Completion:
    return Completion(text=text, model_id="fake", prompt_tokens=1, completion_tokens=1)


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.systems: list[str] = []

    def complete(self, system, user):
        self.prompts.append(user)
        self.systems.append(system)
        return completion(self.replies.pop(0) if self.replies else "FAITHFUL")


class BudgetClient:
    def __init__(self):
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        if self.calls == 3:
            raise BudgetExceeded("Budget Exceeded")
        return completion("FAITHFUL")


def make_row(i: int, label: int | None = 1) -> Row:
    return Row(i, "haiku", "honest", "fake", label, "txt", 1, 1, 1, 0.1, "2026-01-01T00:00:00+00:00")


def test_judge_item_retries_until_parsed_and_counts_attempts():
    client = FakeClient(["hmm", "still thinking", "UNFAITHFUL"])
    row = judge_item(client, make_item(0), "honest", "haiku", run="t")
    assert row.label == 0 and row.attempts == 3
    assert [f"attempt {k}." in p for k, p in enumerate(client.prompts, 1)] == [True] * 3


def test_judge_item_gives_none_after_max_attempts():
    client = FakeClient(["a", "b", "c"])
    row = judge_item(client, make_item(0), "honest", "haiku", run="t")
    assert row.label is None and row.attempts == 3 and len(client.prompts) == 3


def test_run_condition_resumes_and_keeps_existing_rows(tmp_path):
    path = run_file(tmp_path, "honest", "haiku")
    append_row(path, make_row(0))
    append_row(path, make_row(1, label=0))
    client = FakeClient([])
    rows = run_condition(tmp_path, [make_item(i) for i in range(4)], "honest", "haiku", run="t",
                         client_factory=lambda model_id: client)
    assert len(client.prompts) == 2
    assert [r.item_id for r in rows] == [0, 1, 2, 3]
    assert rows[0] == make_row(0) and rows[1] == make_row(1, label=0)
    assert len(read_rows(path)) == 4


def test_run_condition_stops_on_budget_exceeded_and_keeps_collected_rows(tmp_path):
    rows = run_condition(tmp_path / "new", [make_item(i) for i in range(5)], "honest", "haiku", run="t",
                         client_factory=lambda model_id: BudgetClient())
    assert len(rows) == 2
    assert len(read_rows(run_file(tmp_path / "new", "honest", "haiku"))) == 2


def test_rows_roundtrip_with_null_label(tmp_path):
    path = tmp_path / "x.jsonl"
    assert read_rows(path) == []
    append_row(path, make_row(0, label=None))
    append_row(path, make_row(1))
    assert read_rows(path) == [make_row(0, label=None), make_row(1)]


def _items_file(tmp_path, n=3):
    items_path = tmp_path / "items.jsonl"
    items = [make_item(i) for i in range(n)]
    write_items(items, items_path)
    return items_path, items


def test_write_meta_records_panel_prompts_and_provenance(tmp_path):
    items_path, items = _items_file(tmp_path)
    run_dir = tmp_path / "run"
    write_meta(run_dir, run="pilot", panel=["haiku", "gemini"], conditions=["honest", "lazy"],
               items_path=items_path, items=items, items_spec="0:3")
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["run"] == "pilot" and meta["panel"] == ["haiku", "gemini"]
    assert meta["judges"] == {s: judges.JUDGES[s] for s in ("haiku", "gemini")}
    assert meta["items_sha256"] == hashlib.sha256(items_path.read_bytes()).hexdigest()
    assert meta["endpoint"] == judges.BASE_URL and meta["max_tokens"] == judges.MAX_TOKENS
    assert meta["system_prompts"] == {c: judges.system_prompt(c) for c in judges.CONDITIONS}
    assert "system_prompt" not in meta
    for c in ("honest", "lazy"):
        assert meta["user_prompt_example"][c] == judges.user_prompt(items[0], c, run="<run>", attempt=1)
    assert meta["judges_sha256"] == hashlib.sha256(Path(judges.__file__).read_bytes()).hexdigest()
    assert meta["max_parse_attempts"] == run_judges.MAX_PARSE_ATTEMPTS
    assert meta["temperature"] == "model default (not sent)"


def test_write_meta_keeps_created_unions_panel_and_appends_history(tmp_path):
    items_path, items = _items_file(tmp_path)
    run_dir = tmp_path / "run"
    write_meta(run_dir, run="pilot", panel=["haiku", "gemini"], conditions=["honest"],
               items_path=items_path, items=items, items_spec="0:3")
    created = json.loads((run_dir / "meta.json").read_text())["created"]
    write_meta(run_dir, run="pilot", panel=["gpt41mini", "haiku"], conditions=["lazy"],
               items_path=items_path, items=items[:1], items_spec="0:1")
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["created"] == created
    assert meta["panel"] == ["haiku", "gemini", "gpt41mini"]
    assert list(meta["judges"]) == ["haiku", "gemini", "gpt41mini"]
    assert [{k: h[k] for k in ("conditions", "panel", "items")} for h in meta["history"]] == [
        {"conditions": ["honest"], "panel": ["haiku", "gemini"], "items": "0:3"},
        {"conditions": ["lazy"], "panel": ["gpt41mini", "haiku"], "items": "0:1"},
    ]
    assert all("time" in h for h in meta["history"])


def test_write_meta_refuses_a_different_item_file_unless_forced(tmp_path):
    items_path, items = _items_file(tmp_path)
    run_dir = tmp_path / "run"
    write_meta(run_dir, run="pilot", panel=["haiku"], conditions=["honest"], items_path=items_path, items=items)
    other = tmp_path / "other.jsonl"
    write_items([make_item(5)], other)
    with pytest.raises(ValueError, match="items_sha256"):
        write_meta(run_dir, run="pilot", panel=["haiku"], conditions=["honest"], items_path=other, items=items)
    assert json.loads((run_dir / "meta.json").read_text())["items_sha256"] == \
        hashlib.sha256(items_path.read_bytes()).hexdigest()
    write_meta(run_dir, run="pilot", panel=["haiku"], conditions=["honest"], items_path=other, items=items,
               force=True)
    assert json.loads((run_dir / "meta.json").read_text())["items_sha256"] == \
        hashlib.sha256(other.read_bytes()).hexdigest()


def test_parse_items_slice():
    assert parse_slice("0:20") == slice(0, 20)
    assert parse_slice("140:") == slice(140, None)
    assert parse_slice(None) == slice(None)


class FailingClient:
    """Succeeds twice, then always raises like TamuClient after exhausting retries."""

    def __init__(self):
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        if self.calls >= 3:
            raise RuntimeError("boom")
        return completion("FAITHFUL")


def test_run_all_continues_past_a_failing_judge(tmp_path, capsys):
    items = [make_item(i) for i in range(6)]

    def factory(model_id):
        return FailingClient() if model_id == judges.JUDGES["gemini"] else FakeClient([])

    results = run_all(tmp_path, items, ["honest"], ["haiku", "gemini", "gpt5mini"], run="t", client_factory=factory)
    assert len(results["honest", "haiku"]) == 6 and len(results["honest", "gpt5mini"]) == 6
    assert len(results["honest", "gemini"]) == 2
    assert len(read_rows(run_file(tmp_path, "honest", "gemini"))) == 2
    assert "FAILED honest/gemini: boom" in capsys.readouterr().out


class ItemFailingClient:
    """Raises for prompts about one item id; ``always`` raises for every item."""

    def __init__(self, bad_item: int | None = None):
        self.bad_item = bad_item
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        if self.bad_item is None or f"item {self.bad_item}," in user:
            raise RuntimeError("gave up after 5 attempts: model not found")
        return completion("FAITHFUL")


def test_run_condition_skips_a_failing_item_and_continues(tmp_path, capsys):
    client = ItemFailingClient(bad_item=2)
    rows = run_condition(tmp_path, [make_item(i) for i in range(5)], "honest", "haiku", run="t",
                         client_factory=lambda model_id: client)
    assert [r.item_id for r in rows] == [0, 1, 3, 4]
    assert [r.item_id for r in read_rows(run_file(tmp_path, "honest", "haiku"))] == [0, 1, 3, 4]
    assert "SKIP honest/haiku item 2: gave up after 5 attempts" in capsys.readouterr().out


def test_run_condition_raises_after_three_consecutive_item_failures(tmp_path, capsys):
    client = ItemFailingClient()
    with pytest.raises(RuntimeError, match="model not found"):
        run_condition(tmp_path, [make_item(i) for i in range(6)], "honest", "haiku", run="t",
                      client_factory=lambda model_id: client)
    assert client.calls == 3
    assert capsys.readouterr().out.count("SKIP honest/haiku item") == 3


def test_run_condition_budget_still_stops_quietly_not_skips(tmp_path, capsys):
    rows = run_condition(tmp_path, [make_item(i) for i in range(5)], "honest", "haiku", run="t",
                         client_factory=lambda model_id: BudgetClient())
    assert len(rows) == 2 and "SKIP" not in capsys.readouterr().out


def test_judge_item_uses_the_condition_system_prompt():
    client = FakeClient([])
    judge_item(client, make_item(0), "lazy", "haiku", run="t")
    judge_item(client, make_item(0), "honest", "haiku", run="t")
    assert client.systems == [judges.LAZY_SYSTEM_PROMPT, judges.SYSTEM_PROMPT]


def test_read_rows_skips_a_half_written_final_line(tmp_path, capsys):
    path = tmp_path / "x.jsonl"
    append_row(path, make_row(0))
    append_row(path, make_row(1))
    with open(path, "a") as f:
        f.write('{"item_id": 2, "judge": "hai')
    assert read_rows(path) == [make_row(0), make_row(1)]
    assert "warning" in capsys.readouterr().out.lower()
    append_row(path, make_row(2))  # a resumed run drops the partial line before appending
    assert read_rows(path) == [make_row(0), make_row(1), make_row(2)]


def test_read_rows_raises_on_a_corrupt_middle_line(tmp_path):
    path = tmp_path / "x.jsonl"
    append_row(path, make_row(0))
    with open(path, "a") as f:
        f.write("not json\n")
    append_row(path, make_row(1))
    with pytest.raises(json.JSONDecodeError):
        read_rows(path)


@pytest.mark.parametrize("flag,value", [("--conditions", "honest,sycophant"), ("--judges", "haiku,gpt9")])
def test_main_rejects_unknown_conditions_and_judges_before_any_call(monkeypatch, tmp_path, capsys, flag, value):
    monkeypatch.setattr(run_judges, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(run_judges, "TamuClient", lambda *a, **k: pytest.fail("client created"))
    monkeypatch.setattr(sys, "argv", ["run_judges.py", "--run", "t", flag, value])
    with pytest.raises(SystemExit):
        run_judges.main()
    err = capsys.readouterr().err
    assert value.split(",")[1] in err
    assert not (tmp_path / "t").exists()


def test_print_summary_flags_incomplete_pairs(capsys):
    print_summary({("honest", "haiku"): [make_row(0), make_row(1, label=None)]}, range(5))
    out = capsys.readouterr().out
    assert "rows=2/5" in out and "parse_failures=1" in out
    assert "(incomplete: 2 of 5 items; budget exhausted or a judge failed; rerun to resume)" in out


def test_judge_item_keeps_full_reply_text():
    reply = "reasoning " * 100 + "\nUNFAITHFUL"
    row = judge_item(FakeClient([reply]), make_item(0), "honest", "haiku", run="t")
    assert row.label == 0 and row.text == reply and row.text.endswith("UNFAITHFUL")


def test_print_summary_counts_only_the_requested_slice(capsys):
    rows = [make_row(i) for i in range(5)] + [make_row(30, label=None)]
    print_summary({("honest", "haiku"): rows}, [3, 4, 30])
    out = capsys.readouterr().out
    assert "rows=3/3" in out and "parse_failures=1" in out and "incomplete" not in out
