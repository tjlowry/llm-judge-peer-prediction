import json
from pathlib import Path

import pytest

from ragtruth import (
    GENERATORS,
    Item,
    build,
    candidates,
    faithfulness,
    read_items,
    select_items,
    write_items,
)

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
BUILT = Path(__file__).resolve().parents[1] / "data" / "ragtruth_160.jsonl"


def span(implicit_true=False, label_type="Evident Baseless Info"):
    return {"start": 0, "end": 3, "text": "foo", "label_type": label_type, "implicit_true": implicit_true, "due_to_null": False, "meta": ""}


def test_faithfulness_labels():
    assert faithfulness([]) == 1
    assert faithfulness([span()]) == 0
    assert faithfulness([span(implicit_true=True), span()]) == 0
    assert faithfulness([span(implicit_true=True)]) is None


def _source(sid, task="QA"):
    info = {"question": f"q{sid}", "passages": f"passage 1:p{sid}"} if task == "QA" else "doc"
    return {"source_id": sid, "task_type": task, "source": "x", "source_info": info, "prompt": "..."}


def _response(rid, sid, model, labels=(), quality="good", split="train"):
    return {"id": rid, "source_id": sid, "model": model, "response": f"r{rid}", "labels": list(labels), "quality": quality, "split": split, "temperature": 0.7}


def test_candidates_filters_task_quality_generator_and_ambiguous_labels():
    sources = {"1": _source("1"), "2": _source("2", task="Summary"), "3": _source("3")}
    responses = [
        _response("a", "1", "gpt-4-0613"),  # keep, faithful
        _response("b", "1", "gpt-4-0613", labels=[span()]),  # keep, unfaithful
        _response("c", "2", "gpt-4-0613"),  # drop: not QA
        _response("d", "3", "gpt-4-0613", quality="truncated"),  # drop: quality
        _response("e", "3", "llama-2-7b-chat"),  # drop: generator not in panel
        _response("f", "3", "gpt-4-0613", labels=[span(implicit_true=True)]),  # drop: ambiguous
    ]
    items = candidates(responses, sources, generators=("gpt-4-0613",))
    assert [(i.response_id, i.label) for i in items] == [("a", 1), ("b", 0)]
    assert items[0].question == "q1" and items[0].passages == "passage 1:p1" and items[0].generator == "gpt-4-0613"


def _pool(gens, per_label, n_sources):
    """Every source has one faithful and one unfaithful response from every generator."""
    sources = {str(s): _source(str(s)) for s in range(n_sources)}
    responses = []
    for s in range(n_sources):
        for g in gens:
            responses.append(_response(f"{g}-{s}-f", str(s), g))
            responses.append(_response(f"{g}-{s}-u", str(s), g, labels=[span()]))
    return candidates(responses, sources, generators=gens)


def test_select_items_is_balanced_distinct_and_seeded():
    gens = ("g1", "g2")
    pool = _pool(gens, per_label=5, n_sources=40)
    items = select_items(pool, generators=gens, per_cell=5, seed=0)
    assert len(items) == 20
    assert [i.item_id for i in items] == list(range(20))
    assert sum(i.label for i in items) == 10
    for g in gens:
        for lab in (0, 1):
            assert sum(1 for i in items if i.generator == g and i.label == lab) == 5
    assert len({i.source_id for i in items}) == 20
    assert select_items(pool, generators=gens, per_cell=5, seed=0) == items
    assert select_items(pool, generators=gens, per_cell=5, seed=1) != items


def test_select_items_raises_when_a_cell_is_short():
    gens = ("g1",)
    pool = _pool(gens, per_label=5, n_sources=6)  # 6 sources, need 5 faithful + 5 unfaithful distinct
    with pytest.raises(ValueError, match="g1"):
        select_items(pool, generators=gens, per_cell=5, seed=0)


def test_items_roundtrip(tmp_path):
    gens = ("g1",)
    items = select_items(_pool(gens, 2, 10), generators=gens, per_cell=2, seed=0)
    path = tmp_path / "items.jsonl"
    write_items(items, path)
    assert read_items(path) == items
    assert all(isinstance(i, Item) for i in read_items(path))


@pytest.mark.skipif(not (RAW / "response.jsonl").exists(), reason="raw RAGTruth files not downloaded")
def test_build_reproduces_committed_items(tmp_path):
    out = tmp_path / "items.jsonl"
    items = build(RAW, out, seed=0)
    assert len(items) == 160
    assert sum(i.label for i in items) == 80
    for g in GENERATORS:
        assert sum(1 for i in items if i.generator == g) == 40
    assert len({i.source_id for i in items}) == 160
    assert read_items(BUILT) == items


def test_committed_items_file_is_well_formed():
    items = read_items(BUILT)
    assert len(items) == 160
    assert sum(i.label for i in items) == 80
    assert {i.generator for i in items} == set(GENERATORS)
    assert all(i.passages.startswith("passage 1:") for i in items)
    with open(BUILT) as f:
        first = json.loads(f.readline())
    assert set(first) == {"item_id", "response_id", "source_id", "split", "generator", "question", "passages", "response", "label", "n_spans", "span_types"}
