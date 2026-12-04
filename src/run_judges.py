"""Resumable judge-collection loop: one JSONL per (condition, judge), plus a CLI.

Design: ``prep/2026-11-06-judges-design.md``. Rows are appended as they arrive, so an
interrupted or budget-limited run resumes by skipping item_ids already on disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import judges
from judges import BudgetExceeded, TamuClient, parse_label, system_prompt, user_prompt
from ragtruth import DATA_DIR, Item, read_items

RUNS_DIR = DATA_DIR / "runs"
MAX_PARSE_ATTEMPTS = 3
MAX_CONSECUTIVE_ITEM_FAILURES = 3


@dataclass(frozen=True)
class Row:
    item_id: int
    judge: str
    condition: str
    model_id: str
    label: int | None  # 1 faithful, 0 unfaithful, None if never parseable
    text: str  # full text of the last reply, so the verdict line can be audited
    prompt_tokens: int
    completion_tokens: int
    attempts: int
    elapsed_s: float
    timestamp: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_file(run_dir: Path, condition: str, judge: str) -> Path:
    return run_dir / f"{condition}_{judge}.jsonl"


def read_rows(path: Path) -> list[Row]:
    """All rows in ``path`` (empty list if absent).

    A half-written final line (an interrupted append) is skipped with a printed warning; an
    invalid line anywhere else raises.
    """
    if not path.exists():
        return []
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    rows: list[Row] = []
    for k, line in enumerate(lines):
        try:
            rows.append(Row(**json.loads(line)))
        except (json.JSONDecodeError, TypeError):
            if k < len(lines) - 1:
                raise
            print(f"warning: {path}: skipping invalid final line (interrupted write?): {line[:80]!r}")
    return rows


def _drop_partial_last_line(path: Path) -> None:
    """Truncate an unterminated final line so the next append starts on a fresh line."""
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        path.write_bytes(data[: data.rfind(b"\n") + 1])


def append_row(path: Path, row: Row) -> None:
    if path.exists():
        _drop_partial_last_line(path)
    with open(path, "a") as f:
        f.write(json.dumps(asdict(row)) + "\n")
        f.flush()


def judge_item(
    client: Any, item: Item, condition: str, judge: str, *, run: str, max_parse_attempts: int = MAX_PARSE_ATTEMPTS,
) -> Row:
    """Ask until the reply parses (at most ``max_parse_attempts`` calls); label is None if it never does. Row.text is the last reply, untruncated."""
    start = time.monotonic()
    prompt_tokens = completion_tokens = attempts = 0
    label: int | None = None
    for k in range(1, max_parse_attempts + 1):
        reply = client.complete(system_prompt(condition), user_prompt(item, condition, run=run, attempt=k))
        attempts = k
        prompt_tokens += reply.prompt_tokens
        completion_tokens += reply.completion_tokens
        label = parse_label(reply.text)
        if label is not None:
            break
    return Row(item.item_id, judge, condition, reply.model_id, label, reply.text,
               prompt_tokens, completion_tokens, attempts, time.monotonic() - start, _now())


def run_condition(
    run_dir: Path, items: Sequence[Item], condition: str, judge: str, *, run: str,
    client_factory: Callable[[str], Any],
) -> list[Row]:
    """Judge every item not yet on disk, appending each row at once; stop quietly on BudgetExceeded.

    An item whose call fails (``RuntimeError``: retries exhausted, gateway error) is skipped with a
    ``SKIP`` line and no row, so a rerun retries it; after ``MAX_CONSECUTIVE_ITEM_FAILURES``
    consecutive failed items the last error is raised and ``run_all`` reports the pair as FAILED.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_file(run_dir, condition, judge)
    done = {r.item_id for r in read_rows(path)}
    client = client_factory(judges.JUDGES[judge])
    consecutive_failures = 0
    try:
        for item in items:
            if item.item_id in done:
                continue
            try:
                row = judge_item(client, item, condition, judge, run=run)
            except BudgetExceeded:
                raise
            except RuntimeError as exc:
                print(f"SKIP {condition}/{judge} item {item.item_id}: {str(exc)[:200]}")
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_ITEM_FAILURES:
                    raise
                continue
            consecutive_failures = 0
            append_row(path, row)
    except BudgetExceeded:
        pass
    by_id = {r.item_id: r for r in read_rows(path)}
    return [by_id[k] for k in sorted(by_id)]


def write_meta(
    run_dir: Path, *, run: str, panel: Sequence[str], conditions: Sequence[str], items_path: Path,
    items: Sequence[Item], items_spec: str = "all", force: bool = False,
) -> None:
    """Write or update ``meta.json`` in ``run_dir``.

    Keeps the first ``created``; ``panel`` is the union (first-appearance order) of every panel
    recorded so far; each invocation is appended to ``history``. Raises ``ValueError`` if the run
    was started on a different item file, unless ``force``.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "meta.json"
    meta = json.loads(path.read_text()) if path.exists() else {"created": _now()}
    items_sha256 = hashlib.sha256(items_path.read_bytes()).hexdigest()
    previous_sha = meta.get("items_sha256")
    if previous_sha is not None and previous_sha != items_sha256 and not force:
        raise ValueError(f"{path}: items_sha256 {previous_sha[:12]}… differs from {items_path} "
                         f"({items_sha256[:12]}…); use a new --run label, or --force to overwrite")
    union = list(dict.fromkeys([*meta.get("panel", []), *panel]))
    meta.pop("system_prompt", None)  # superseded by system_prompts
    meta.update(
        run=run,
        panel=union,
        judges={short: judges.JUDGES[short] for short in union},
        endpoint=judges.BASE_URL,
        max_tokens=judges.MAX_TOKENS,
        max_parse_attempts=MAX_PARSE_ATTEMPTS,
        temperature="model default (not sent)",
        system_prompts={c: judges.system_prompt(c) for c in judges.CONDITIONS},
        user_prompt_example=(
            {c: user_prompt(items[0], c, run="<run>", attempt=1) for c in judges.CONDITIONS} if items else None),
        judges_sha256=hashlib.sha256(Path(judges.__file__).read_bytes()).hexdigest(),
        items_sha256=items_sha256,
    )
    meta.setdefault("history", []).append(
        {"time": _now(), "conditions": list(conditions), "panel": list(panel), "items": items_spec})
    path.write_text(json.dumps(meta, indent=2) + "\n")


def parse_slice(spec: str | None) -> slice:
    """``"a:b"`` -> slice(a, b); either end may be empty; None -> all."""
    if spec is None:
        return slice(None)
    start, _, stop = spec.partition(":")
    return slice(int(start) if start else None, int(stop) if stop else None)


def run_all(
    run_dir: Path, items: Sequence[Item], conditions: Sequence[str], panel: Sequence[str], *, run: str,
    client_factory: Callable[[str], Any],
) -> dict[tuple[str, str], list[Row]]:
    """Run every (condition, judge) pair; a failing pair is reported and skipped, keeping its flushed rows."""
    results: dict[tuple[str, str], list[Row]] = {}
    for condition in conditions:
        for judge in panel:
            try:
                results[condition, judge] = run_condition(
                    run_dir, items, condition, judge, run=run, client_factory=client_factory)
            except RuntimeError as exc:  # GatewayError or retries exhausted (expired cookie, model not found)
                print(f"FAILED {condition}/{judge}: {str(exc)[:200]}")
                results[condition, judge] = read_rows(run_file(run_dir, condition, judge))
    return results


def print_summary(results: dict[tuple[str, str], list[Row]], item_ids: Collection[int]) -> None:
    """One line per pair, counting only rows whose item_id is in ``item_ids`` (the requested slice)."""
    wanted = set(item_ids)
    n_items = len(wanted)
    for (condition, judge), rows in results.items():
        rows = [r for r in rows if r.item_id in wanted]
        failures = sum(r.label is None for r in rows)
        tokens_in = sum(r.prompt_tokens for r in rows)
        tokens_out = sum(r.completion_tokens for r in rows)
        line = (f"{condition:7s} {judge:10s} rows={len(rows)}/{n_items} parse_failures={failures} "
                f"prompt_tokens={tokens_in} completion_tokens={tokens_out}")
        if len(rows) < n_items:
            line += (f"  (incomplete: {len(rows)} of {n_items} items; "
                     "budget exhausted or a judge failed; rerun to resume)")
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="run name; output goes to data/runs/<run>/")
    parser.add_argument("--conditions", default="honest,lazy")
    parser.add_argument("--judges", default=",".join(judges.DEFAULT_PANEL))
    parser.add_argument("--items", default=None, help="start:stop slice over the item file (default all)")
    parser.add_argument("--force", action="store_true",
                        help="allow a run directory started on a different item file")
    args = parser.parse_args()

    conditions = args.conditions.split(",")
    panel = args.judges.split(",")
    unknown = [c for c in conditions if c not in judges.CONDITIONS]
    if unknown:
        parser.error(f"unknown condition(s) {', '.join(unknown)}; choose from {', '.join(judges.CONDITIONS)}")
    unknown = [j for j in panel if j not in judges.JUDGES]
    if unknown:
        parser.error(f"unknown judge(s) {', '.join(unknown)}; choose from {', '.join(judges.JUDGES)}")

    items_path = DATA_DIR / "ragtruth_160.jsonl"
    items = read_items(items_path)[parse_slice(args.items)]
    run_dir = RUNS_DIR / args.run
    try:
        write_meta(run_dir, run=args.run, panel=panel, conditions=conditions, items_path=items_path, items=items,
                   items_spec=args.items or "all", force=args.force)
    except ValueError as exc:
        parser.error(str(exc))

    results = run_all(run_dir, items, conditions, panel, run=args.run,
                      client_factory=lambda model_id: TamuClient(model_id))
    print_summary(results, [item.item_id for item in items])


if __name__ == "__main__":
    main()
