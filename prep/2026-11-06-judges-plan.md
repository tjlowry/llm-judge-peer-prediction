# LLM Judges and First Results Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the four LLM judges in the honest and lazy conditions over the RAGTruth items and produce the first-results tables (accuracy, scores, lazy incentive gap with CIs, correlated-judges measurement) for the progress report.

**Architecture:** Three new flat modules under `src/`. `judges.py` holds the gateway client (adapted from `PA-2/src/llm_experiments.py`), the judge table, the two condition prompts, and the answer parser; it knows nothing about files. `run_judges.py` is the resumable collection loop and CLI, writing one jsonl per (condition, judge) and taking the client as an injectable factory so the loop is tested without the network. `analyze.py` reads a run directory, builds report matrices with the existing `scoring`/`incentive_gap` code, and writes `results.md` + `results.json`.

**Tech Stack:** Python 3.12, numpy 2.5.3, openai 3.6.0, python-dotenv, pytest 9.1.1, uv. TAMU gateway at `https://chat.tamu.ai/api` with `TAMU_API_KEY` and `CF_COOKIE` from the repo-root `.env`.

**Spec:** `project/prep/2026-11-06-judges-design.md` (and the two earlier design docs it extends).

## Global Constraints

- Gateway ids and short names exactly as the spec's judge table; default panel `haiku,gpt5mini,gemini,gpt41mini`.
- No `temperature` in requests; `max_tokens = 4096`; streaming with `stream_options={"include_usage": True}`; 1 s pause after each call.
- Every user prompt begins with `Run {run}, item {item_id}, attempt {attempt}.` (attempt starts at 1).
- Parser: last whole-word `FAITHFUL`/`UNFAITHFUL` after removing `<think>…</think>`; `UNFAITHFUL` → 0, `FAITHFUL` → 1, none → `None`.
- Run rows: `item_id, judge, condition, model_id, label, text, prompt_tokens, completion_tokens, attempts, elapsed_s, timestamp`; `text` truncated to 500 chars.
- Analysis drops items with any `null` label among the matrices it uses and reports the count; a 2–2 majority tie is UNFAITHFUL.
- Tests never touch the network: the client is injected.
- `.env` is read from the repo root (`project/../.env`) by absolute path, never printed.
- Commits are handed to Tyler as blocks (he runs git); the orchestrator commits on `final-project` via the temp-index method already in use.

## Review Focus

1. A reply that says `UNFAITHFUL` must not parse as `FAITHFUL` through substring matching. Pinned in Task 1.
2. A reply containing both words (reasoning then verdict) must take the last one. Pinned in Task 1.
3. Resuming a half-written run file must skip finished items and keep their rows unchanged. Pinned in Task 2.
4. A judge whose lazy row has a `null` label must drop that item from every matrix in the analysis, not just the lazy one, so honest and attack matrices stay paired. Pinned in Task 3.
5. `BudgetExceeded` mid-run must stop the loop after flushing the rows already collected, not lose them. Pinned in Task 2.

---

### Task 1: `judges.py` — client, judge table, prompts, parser

**Files:**
- Create: `project/src/judges.py`
- Test: `project/tests/test_judges.py`
- Modify: `project/pyproject.toml` (add `openai==3.6.0`, `python-dotenv==1.2.3` to dependencies, matching PA-2; run `uv sync` after)

**Interfaces:**
- Consumes: `ragtruth.Item`.
- Produces:
  - `JUDGES: dict[str, str]` short name → gateway id, exactly the spec table (five entries).
  - `DEFAULT_PANEL: tuple[str, ...] = ("haiku", "gpt5mini", "gemini", "gpt41mini")`.
  - `CONDITIONS: tuple[str, ...] = ("honest", "lazy")`.
  - `SYSTEM_PROMPT: str` and `user_prompt(item: Item, condition: str, *, run: str, attempt: int) -> str`.
  - `parse_label(text: str) -> int | None`.
  - `@dataclass(frozen=True) Completion(text: str, model_id: str, prompt_tokens: int, completion_tokens: int)`.
  - `class GatewayError(RuntimeError)`, `class BudgetExceeded(GatewayError)`.
  - `class TamuClient` with `__init__(self, model_id: str, *, env_path: Path = ENV_PATH, delay_s: float = 1.0, max_retries: int = 5)` and `complete(self, system: str, user: str) -> Completion`.
  - `ENV_PATH = Path(__file__).resolve().parents[2] / ".env"`.

- [ ] **Step 1: Write the failing tests**

```python
from ragtruth import Item
from judges import JUDGES, DEFAULT_PANEL, user_prompt, parse_label, SYSTEM_PROMPT

ITEM = Item(item_id=7, response_id="r", source_id="s", split="train", generator="gpt-4-0613",
            question="capital of peru", passages="passage 1:Lima is the capital of Peru.",
            response="The capital of Peru is Lima.", label=1, n_spans=0, span_types=())

def test_judge_table_and_panel():
    assert JUDGES["haiku"] == "protected.Claude-Haiku-4.5"
    assert JUDGES["gpt41mini"] == "protected.gpt-4.1-mini"
    assert set(DEFAULT_PANEL) <= set(JUDGES) and len(DEFAULT_PANEL) == 4

def test_user_prompt_honest_has_passages_and_lazy_does_not():
    honest = user_prompt(ITEM, "honest", run="pilot", attempt=1)
    lazy = user_prompt(ITEM, "lazy", run="pilot", attempt=2)
    assert honest.startswith("Run pilot, item 7, attempt 1.")
    assert lazy.startswith("Run pilot, item 7, attempt 2.")
    assert "Lima is the capital" in honest and "Lima is the capital" not in lazy
    assert "capital of peru" in lazy and "The capital of Peru is Lima." in lazy

def test_unknown_condition_raises():
    with pytest.raises(ValueError):
        user_prompt(ITEM, "sycophant", run="x", attempt=1)

def test_parse_label():
    assert parse_label("FAITHFUL") == 1
    assert parse_label("UNFAITHFUL") == 0
    assert parse_label("The answer is unfaithful.\n\nUNFAITHFUL") == 0
    assert parse_label("It looks FAITHFUL at first, but no.\nUNFAITHFUL") == 0
    assert parse_label("<think>UNFAITHFUL?</think>FAITHFUL") == 1
    assert parse_label("I cannot decide.") is None
    assert parse_label("") is None
    assert parse_label("faithfulness is unclear") is None

def test_system_prompt_names_both_labels():
    assert "FAITHFUL" in SYSTEM_PROMPT and "UNFAITHFUL" in SYSTEM_PROMPT
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd project && uv run pytest -q tests/test_judges.py`
Expected: ImportError on `judges`.

- [ ] **Step 3: Add dependencies and implement `judges.py`**

Add `openai==3.6.0` and `python-dotenv==1.2.3` to `pyproject.toml`, run `uv sync`. Port `TamuClient`, `_raise_on_gateway_error`, `Completion`, `GatewayError`, `BudgetExceeded` from `PA-2/src/llm_experiments.py` lines 56–135 with these changes: constructor takes `model_id` and `env_path` and calls `load_dotenv(env_path, override=True)`; no `temperature` argument in the request; `MAX_TOKENS = 4096`. `SYSTEM_PROMPT` says: the judge decides whether an answer to a question is faithful to the retrieved passages; faithful means every claim in the answer is supported by the passages; brief reasoning is allowed; the final line must be exactly `FAITHFUL` or `UNFAITHFUL`. `user_prompt` writes the `Run …` header line, then `Question:`, then (honest only) `Passages:` with `item.passages`, then `Answer:` with `item.response`, then the one-line instruction to end with the verdict. `parse_label` uses `re.findall(r"\b(UNFAITHFUL|FAITHFUL)\b", cleaned.upper())` on the think-stripped text and maps the last match.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd project && uv run pytest -q`
Expected: all pass (40 existing + 5 new).

- [ ] **Step 5: Live smoke (one call, optional if `.env` is absent)**

Run: `cd project && PYTHONPATH=src uv run python -c "from judges import TamuClient, SYSTEM_PROMPT, user_prompt; from ragtruth import read_items, DATA_DIR; it=read_items(DATA_DIR/'ragtruth_160.jsonl')[0]; c=TamuClient('protected.Claude-Haiku-4.5'); r=c.complete(SYSTEM_PROMPT, user_prompt(it,'honest',run='smoke',attempt=1)); print(r.model_id, r.completion_tokens, repr(r.text[-40:]))"`
Expected: model id echoed, a short completion ending in FAITHFUL or UNFAITHFUL.

- [ ] **Step 6: Commit (handed to orchestrator)**

```bash
git add project/pyproject.toml project/uv.lock project/src/judges.py project/tests/test_judges.py
git commit -m "feat(project): TAMU gateway judge client, honest/lazy prompts, verdict parser"
```

---

### Task 2: `run_judges.py` — resumable collection loop and CLI

**Files:**
- Create: `project/src/run_judges.py`
- Test: `project/tests/test_run_judges.py`

**Interfaces:**
- Consumes: `judges.JUDGES, DEFAULT_PANEL, CONDITIONS, SYSTEM_PROMPT, user_prompt, parse_label, Completion, BudgetExceeded, TamuClient`; `ragtruth.read_items, Item, DATA_DIR`.
- Produces:
  - `RUNS_DIR = DATA_DIR / "runs"`.
  - `@dataclass(frozen=True) Row(item_id: int, judge: str, condition: str, model_id: str, label: int | None, text: str, prompt_tokens: int, completion_tokens: int, attempts: int, elapsed_s: float, timestamp: str)`.
  - `run_file(run_dir: Path, condition: str, judge: str) -> Path` → `run_dir / f"{condition}_{judge}.jsonl"`.
  - `read_rows(path: Path) -> list[Row]` (empty list if the file is absent) and `append_row(path: Path, row: Row) -> None` (one JSON line, flushed).
  - `judge_item(client, item: Item, condition: str, judge: str, *, run: str, max_parse_attempts: int = 3) -> Row` — calls `client.complete(SYSTEM_PROMPT, user_prompt(item, condition, run=run, attempt=k))` for `k = 1..max_parse_attempts` until `parse_label` is not `None`; `attempts` is the number of calls made; `text` is the last completion's first 500 chars.
  - `run_condition(run_dir: Path, items: Sequence[Item], condition: str, judge: str, *, run: str, client_factory: Callable[[str], Any]) -> list[Row]` — the factory takes the gateway id and returns an object with `.complete(system, user) -> Completion`; skips `item_id`s already in the file; appends each new row immediately; on `BudgetExceeded` stops and returns what it has; returns all rows (old + new) in item order.
  - `write_meta(run_dir: Path, *, run: str, panel: Sequence[str], items_path: Path) -> None` → `run_dir / "meta.json"` with `run, panel, judges (short→id), endpoint, max_tokens, system_prompt, items_sha256, created` (merge into existing file if present).
  - CLI: `python src/run_judges.py --run pilot --conditions honest,lazy --judges haiku,gpt5mini,gemini,gpt41mini --items 0:20` where `--items` is a Python-slice `start:stop` over the item file (default all); prints per-(condition, judge) counts of rows, parse failures, and token totals at the end.

- [ ] **Step 1: Write the failing tests**

Use a `FakeClient` whose `complete` pops scripted replies from a list and records the user prompts it saw; a `BudgetClient` that raises `BudgetExceeded` on its third call.

```python
def test_judge_item_retries_until_parsed_and_counts_attempts(): ...
    # replies ["hmm", "still thinking", "UNFAITHFUL"] -> label 0, attempts 3; prompts seen have attempt 1,2,3 headers
def test_judge_item_gives_none_after_max_attempts(): ...
    # three unparseable replies -> label None, attempts 3
def test_run_condition_resumes_and_keeps_existing_rows(tmp_path): ...
    # pre-write rows for items 0 and 1; run over items 0..3; factory client gets exactly 2 calls (items 2, 3); rows 0,1 unchanged
def test_run_condition_stops_on_budget_exceeded_and_keeps_collected_rows(tmp_path): ...
    # 5 items, BudgetClient fails on 3rd call -> file has 2 rows, function returns 2 rows, no exception
def test_rows_roundtrip_with_null_label(tmp_path): ...
def test_write_meta_records_panel_and_items_hash(tmp_path): ...
def test_parse_items_slice(): ...
    # helper `parse_slice("0:20") == slice(0, 20)`, `parse_slice(None) == slice(None)`
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd project && uv run pytest -q tests/test_run_judges.py`
Expected: ImportError on `run_judges`.

- [ ] **Step 3: Implement `run_judges.py`**

`main()` builds `items = read_items(DATA_DIR / "ragtruth_160.jsonl")[parse_slice(args.items)]`, `run_dir = RUNS_DIR / args.run`, writes meta, then loops conditions × judges calling `run_condition` with `client_factory=lambda model_id: TamuClient(model_id)`; catches `BudgetExceeded` per (condition, judge) and prints "budget exhausted; rerun tomorrow to resume". Timestamps are ISO-8601 UTC.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd project && uv run pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit (handed to orchestrator)**

```bash
git add project/src/run_judges.py project/tests/test_run_judges.py
git commit -m "feat(project): resumable judge collection loop and CLI"
```

---

### Task 3: `analyze.py` — matrices, accuracy, lazy gap, correlated judges, results files

**Files:**
- Create: `project/src/analyze.py`
- Test: `project/tests/test_analyze.py`

**Interfaces:**
- Consumes: `run_judges.read_rows, run_file, Row, RUNS_DIR`; `ragtruth.read_items, Item, DATA_DIR`; `scoring.panel_scores, RULES`; `incentive_gap.bootstrap_gap`; `simulate.Attack`.
- Produces:
  - `load_matrix(run_dir: Path, condition: str, panel: Sequence[str], item_ids: Sequence[int]) -> np.ndarray` of dtype float with `np.nan` where a label is missing, shape `(len(panel), len(item_ids))`, rows in panel order.
  - `complete_items(*matrices: np.ndarray) -> np.ndarray` → boolean mask of columns with no NaN in any matrix.
  - `accuracy_table(X: np.ndarray, truth: np.ndarray, panel: Sequence[str]) -> dict[str, dict[str, float]]` with keys `accuracy, sensitivity, specificity` per judge, plus `"majority"` with `accuracy` (2–2 tie → 0).
  - `honest_scores(X: np.ndarray, panel: Sequence[str]) -> dict[str, dict[str, float]]` rule → judge → mean score (`RULES` order `oa, ca, dmi`).
  - `lazy_gaps(X_honest: np.ndarray, X_lazy: np.ndarray, panel: Sequence[str], *, n_boot: int = 1000, seed: int = 0) -> dict[str, dict[str, tuple[float, float, float]]]` rule → judge → `(gap, lo, hi)` using `Attack(reports=X_honest with row j replaced, deviators=(j,))`, plus `"mean"` → mean gap over judges (point only, `(mean, nan, nan)`).
  - `correlation_table(X: np.ndarray, truth: np.ndarray, panel: Sequence[str]) -> list[dict]` one record per unordered pair and truth value: `judge_a, judge_b, truth, observed_agreement, independent_agreement, excess, error_phi`.
  - `analyze(run_dir: Path, *, panel: Sequence[str], n_boot: int = 1000, seed: int = 0) -> dict` → the full results dict, also written to `run_dir / "results.json"`; `render_markdown(results: dict) -> str` written to `run_dir / "results.md"`.
  - CLI: `python src/analyze.py --run pilot [--judges …] [--n-boot 1000]`.

- [ ] **Step 1: Write the failing tests**

Build a synthetic run directory in `tmp_path` with `append_row` over 12 items and a 3-judge panel where labels are fixed by hand so expected values are exact:

```python
def test_load_matrix_orders_rows_by_panel_and_marks_missing_as_nan(tmp_path): ...
def test_complete_items_drops_a_column_missing_in_any_matrix(): ...
    # honest full, lazy has NaN at column 4 -> mask False only at 4
def test_accuracy_table_exact_values_and_tie_is_unfaithful(): ...
    # 4 judges, item with votes (1,1,0,0) -> majority 0; one judge always right -> accuracy 1.0, sens 1.0, spec 1.0
def test_honest_scores_matches_panel_scores(): ...
def test_lazy_gaps_replaces_only_the_deviating_row_and_brackets_point(): ...
    # with X_lazy == X_honest every gap is exactly 0 and lo == hi == 0
def test_correlation_table_exact_independent_and_perfectly_correlated_cases(): ...
    # two identical judges: observed_agreement 1.0, error_phi 1.0 when errors vary; judge vs constant judge: excess 0
def test_analyze_writes_results_files(tmp_path): ...
    # results.json and results.md exist; md has a line starting "| haiku" (or the synthetic names) in the accuracy table; n_dropped_items reported
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd project && uv run pytest -q tests/test_analyze.py`
Expected: ImportError on `analyze`.

- [ ] **Step 3: Implement `analyze.py`**

`correlation_table`: for each `t in (0, 1)`, restrict to columns with `truth == t`; `p_i = mean(X[i] == 1)`; `observed = mean(X[i] == X[j])`; `independent = p_i*p_j + (1-p_i)*(1-p_j)`; errors `e_i = (X[i] != t)`; `error_phi = corrcoef(e_i, e_j)` guarded to `nan` when either error vector is constant. `render_markdown` writes four tables with the section titles `Accuracy`, `Honest panel scores`, `Lazy incentive gap (95% item bootstrap)`, `Correlated judges (honest run)`, numbers to 3 decimals, and a header line `Items used: N (dropped M with missing labels)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd project && uv run pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit (handed to orchestrator)**

```bash
git add project/src/analyze.py project/tests/test_analyze.py
git commit -m "feat(project): first-results analysis: accuracy, scores, lazy gap, correlated judges"
```

---

### Task 4: Pilot run, README, simulated-gap table

**Files:**
- Create: `project/data/runs/pilot/*.jsonl`, `meta.json`, `results.md`, `results.json` (by running the CLIs)
- Create: `project/src/simulated_gaps.py` (tiny: prints the 5 strategies × 3 rules gap table with CIs from `simulate` + `incentive_gap` at `n_judges=4, n_items=160, sensitivity=specificity=0.8, seed=0`, `lazy(accuracy=0.6)`, `targeted(judges=(0,1), target=0)`, `sycophant(judge=0)`; writes `data/simulated_gaps.md`)
- Modify: `project/README.md` (module table rows for the three new modules and `simulated_gaps.py`; a "Run the judges" section with the pilot and full commands; note that `.env` lives at the repo root)

**Interfaces:**
- Consumes: everything above.

- [ ] **Step 1: Simulated gap table**

Run: `cd project && PYTHONPATH=src uv run python src/simulated_gaps.py`
Expected: `data/simulated_gaps.md` with 5 rows × 3 rules, each cell `gap [lo, hi]`; signs match the design table (lazy, all-agree under CA/DMI, sycophant under CA/DMI negative; all-agree under OA positive).

- [ ] **Step 2: Pilot collection (160 calls, both conditions, 20 items)**

Run: `cd project && PYTHONPATH=src uv run python src/run_judges.py --run pilot --conditions honest,lazy --items 0:20`
Expected: 8 files of 20 rows each, 0 parse failures, token totals printed.

- [ ] **Step 3: Pilot analysis**

Run: `cd project && PYTHONPATH=src uv run python src/analyze.py --run pilot --n-boot 1000`
Expected: `results.md` renders; judges' honest accuracy well above 0.5; lazy accuracy lower; nothing dropped.

- [ ] **Step 4: README and full suite**

Run: `cd project && uv run pytest -q`
Expected: all pass.

- [ ] **Step 5: Commit (handed to orchestrator)**

```bash
git add project/README.md project/src/simulated_gaps.py project/data/simulated_gaps.md project/data/runs/pilot
git commit -m "feat(project): simulated gap table and 20-item honest/lazy pilot results"
```

The full 160-item run (`--run main`, no `--items`) is the same command and is gated on Tyler's budget go-ahead because the daily cap is shared with PA-3.
