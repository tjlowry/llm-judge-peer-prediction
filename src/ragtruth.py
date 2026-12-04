"""Build the fixed 160-item RAGTruth set: 4 generators x (20 faithful + 20 unfaithful) QA responses.

Design: ``prep/2026-11-06-ragtruth-design.md``. The raw corpus (``data/raw/``) is not
committed; the built set ``data/ragtruth_160.jsonl`` is.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

GENERATORS: tuple[str, ...] = ("gpt-4-0613", "gpt-3.5-turbo-0613", "llama-2-70b-chat", "mistral-7B-instruct")
PER_CELL = 20
RAW_URL = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/"
RAW_FILES = ("response.jsonl", "source_info.jsonl")
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True)
class Item:
    item_id: int
    response_id: str
    source_id: str
    split: str
    generator: str
    question: str
    passages: str
    response: str
    label: int  # 1 faithful, 0 unfaithful
    n_spans: int
    span_types: tuple[str, ...]


def faithfulness(labels: Sequence[dict]) -> int | None:
    """1 if no hallucination spans, 0 if any span is not ``implicit_true``, else None (ambiguous)."""
    if not labels:
        return 1
    if any(not span.get("implicit_true", False) for span in labels):
        return 0
    return None


def load_raw(raw_dir: Path) -> tuple[list[dict], dict[str, dict]]:
    """Read ``response.jsonl`` and ``source_info.jsonl`` (keyed by ``source_id``) from ``raw_dir``."""
    raw_dir = Path(raw_dir)
    missing = [f for f in RAW_FILES if not (raw_dir / f).exists()]
    if missing:
        cmds = "\n".join(f"  curl -sSL -o {raw_dir / f} {RAW_URL}{f}" for f in missing)
        raise FileNotFoundError(f"missing RAGTruth files in {raw_dir}; download with:\n{cmds}")
    with open(raw_dir / "response.jsonl") as f:
        responses = [json.loads(line) for line in f if line.strip()]
    with open(raw_dir / "source_info.jsonl") as f:
        sources = {d["source_id"]: d for d in (json.loads(line) for line in f if line.strip())}
    return responses, sources


def candidates(responses: Iterable[dict], sources: dict[str, dict], *, generators: Sequence[str] = GENERATORS) -> list[Item]:
    """Good-quality QA responses from ``generators`` with an unambiguous label, in corpus order."""
    out: list[Item] = []
    for r in responses:
        src = sources[r["source_id"]]
        if src["task_type"] != "QA" or r["quality"] != "good" or r["model"] not in generators:
            continue
        label = faithfulness(r["labels"])
        if label is None:
            continue
        out.append(
            Item(
                item_id=-1,
                response_id=str(r["id"]),
                source_id=str(r["source_id"]),
                split=r["split"],
                generator=r["model"],
                question=src["source_info"]["question"],
                passages=src["source_info"]["passages"],
                response=r["response"],
                label=label,
                n_spans=len(r["labels"]),
                span_types=tuple(span["label_type"] for span in r["labels"]),
            )
        )
    return out


def select_items(pool: Sequence[Item], *, generators: Sequence[str] = GENERATORS, per_cell: int = PER_CELL, seed: int = 0) -> list[Item]:
    """Pick ``per_cell`` items per (generator, label) cell with distinct sources, smallest cell first.

    Reproducible for a given ``seed``; raises ``ValueError`` naming the first cell that
    cannot be filled without reusing a source.
    """
    rng = np.random.default_rng(seed)
    cells = {(g, lab): [it for it in pool if it.generator == g and it.label == lab] for g in generators for lab in (0, 1)}
    used: set[str] = set()
    chosen: list[Item] = []
    for (g, lab), members in sorted(cells.items(), key=lambda kv: (len(kv[1]), kv[0])):
        order = rng.permutation(len(members))
        picked = []
        for k in order:
            it = members[k]
            if it.source_id in used:
                continue
            used.add(it.source_id)
            picked.append(it)
            if len(picked) == per_cell:
                break
        if len(picked) < per_cell:
            raise ValueError(f"cell generator={g} label={lab}: only {len(picked)} of {per_cell} items with unused sources")
        chosen.extend(picked)
    final = [chosen[k] for k in rng.permutation(len(chosen))]
    return [Item(**{**asdict(it), "item_id": i}) for i, it in enumerate(final)]


def write_items(items: Iterable[Item], path: Path) -> None:
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")


def read_items(path: Path) -> list[Item]:
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [Item(**{**row, "span_types": tuple(row["span_types"])}) for row in rows]


def build(raw_dir: Path = DATA_DIR / "raw", out_path: Path = DATA_DIR / "ragtruth_160.jsonl", *, seed: int = 0) -> list[Item]:
    responses, sources = load_raw(raw_dir)
    items = select_items(candidates(responses, sources), seed=seed)
    write_items(items, out_path)
    return items


if __name__ == "__main__":
    built = build()
    gens = {g: sum(1 for i in built if i.generator == g) for g in GENERATORS}
    print(f"wrote {len(built)} items, {sum(i.label for i in built)} faithful; per generator {gens}", file=sys.stderr)
