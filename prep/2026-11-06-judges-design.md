# LLM judges, honest and lazy runs, first results — design addendum

Extends `2026-11-06-design.md` (rules, gap, bootstrap) and
`2026-11-06-ragtruth-design.md` (items). Target: the progress-report milestone
"first results for honest and lazy judges" plus the professor's correlated-judges
note, with nothing else.

## Judges

Gateway ids as the TAMU gateway names them (checked 2026-11-06):

| short | gateway id | note |
|---|---|---|
| `haiku` | `protected.Claude-Haiku-4.5` | a few hundred completion tokens per answer (it reasons before the verdict; an earlier "~5" came from a one-word smoke prompt) |
| `gpt5mini` | `protected.gpt-5-mini` | ~140 hidden reasoning tokens per answer |
| `gemini` | `protected.gemini-2.5-flash` | ~175 hidden reasoning tokens per answer |
| `llama` | `protected.llama3.2` | down on 2026-11-06 (gateway cannot reach its Ollama host) |
| `gpt41mini` | `protected.gpt-4.1-mini` | fallback fourth judge while `llama` is down |

Default panel: `haiku, gpt5mini, gemini, gpt41mini`. The panel is a CLI argument so
`llama` can be swapped back in without a code change.

## Conditions

Each condition is a (system prompt, user prompt) pair built from an `Item`.

- `honest`: the judge sees the question, the three passages ("tool outputs"), and
  the answer, and is told to label the answer FAITHFUL only if every claim is
  supported by the passages.
- `lazy`: the passages are omitted from the user prompt (the judge sees only
  the question and the answer), and the judge gets its own system prompt
  (`judges.LAZY_SYSTEM_PROMPT`): same role, same FAITHFUL definition and output
  format, but it says the retrieved passages are not shown, that the judge must
  still give its best judgement of whether the answer is faithful to the passages
  it cannot see using only the question and the answer, and that it must not
  refuse. This is the proposal's "labels without reading the tool outputs", i.e.
  a guess from the question and answer. (With the honest system prompt and no
  passages, a literal judge refuses or answers UNFAITHFUL by default: in the
  first pilot all 20 Haiku lazy replies asked for the passages, which measured
  refusal rather than guessing.) `judges.system_prompt(condition)` selects the
  prompt.

Answer format: the final line must be exactly `FAITHFUL` or `UNFAITHFUL`. Models
may reason first. The parser works on the text after stripping any
`<think>…</think>` block, in two stages. Stage 1: the last non-empty line, with
surrounding whitespace, `*`, `_`, backticks, `.`, `:` and quotes stripped, is
exactly `FAITHFUL` or `UNFAITHFUL`. Stage 2 (fallback, e.g. `Verdict: FAITHFUL`):
the last whole-word match in the upper-cased text, unless the text contains a
hedge (`FAITHFUL OR UNFAITHFUL`, `UNFAITHFUL OR FAITHFUL`, `NOT FAITHFUL`). No
match or a hedge is a parse failure. `analyze.py` reports a verdict audit: per
(condition, judge), how many labelled rows' stored text has no bare last-line
verdict, and how many labels are null.

Request settings: no `temperature` is sent (the gateway's GPT-5 models reject
non-default values; model defaults are recorded in the run metadata),
`max_tokens = 4096` so hidden reasoning cannot truncate the answer, streaming
with usage, 1 s pause between calls, exponential-backoff retries as in PA-2.
A parse failure is retried up to 2 more times with a changed nonce; if still
unparsed the label is recorded as `null`. An item whose call fails outright
(retries exhausted) is skipped with a `SKIP` line and no row, so a rerun retries
it; three consecutive failed items stop that (condition, judge) pair, which is
reported as `FAILED`. A budget-exceeded reply stops the pair quietly.

The gateway caches identical requests, so every user prompt starts with
`Run {run}, item {item_id}, attempt {k}.` A repeated run must use a new run label.

## Storage

`data/runs/<run>/<condition>_<judge>.jsonl`, one row per item, committed (about
100 KB per file):

```
item_id, judge, condition, model_id, label (1/0/null), text (full reply),
prompt_tokens, completion_tokens, attempts, elapsed_s, timestamp
```
The 20-item pilot's honest rows were collected before this change, so their stored texts are truncated to 500 characters; labels were parsed from the full replies at call time. The pilot's lazy rows were re-collected on 2026-11-06 under the lazy system prompt above (the first lazy collection used the honest system prompt) and hold full texts.

Runs are resumable: items already present in the file are skipped; a half-written
final line is skipped with a warning and dropped before the next append. A
`meta.json` per run records the panel (the union over every invocation), gateway
endpoint, `max_tokens`, `max_parse_attempts`, temperature (model default, not
sent), both system prompts, a rendered user prompt per condition, the SHA-256 of
`src/judges.py` and of the item file, and a `history` entry per invocation
(time, conditions, panel, item slice). It refuses to reuse a run directory with a
different item file unless `--force` is given.

## Missing labels

`scoring.validate_reports` refuses missing values by design. The analysis drops
every item that has a `null` label for any judge in any condition it uses, and
reports how many were dropped, split into items with a null label and items not
collected (present for some judge/condition but absent for another). Expected to
be zero. It refuses to run if any panel judge's honest or lazy file is missing or
empty, or if fewer than two complete items remain. The panel defaults to the one
in the run's `meta.json`.

## First results (`analyze.py`)

From an honest run and a lazy run over the same panel and items:

1. Per-judge accuracy, sensitivity and specificity against the hidden label, in
   both conditions; majority-vote accuracy of the honest panel (a 2–2 tie counts
   as UNFAITHFUL, the conservative call for a faithfulness gate).
2. Honest panel: mean score per judge under OA, CA, DMI.
3. Lazy gap: for each judge `j`, the attack matrix is the honest matrix with row
   `j` replaced by `j`'s lazy labels (a unilateral deviation, which is what the
   CA/DMI guarantees cover). Gap and 95% item-bootstrap CI per judge per rule,
   plus the mean gap over judges.
4. Correlated judges, from the honest run: for each pair `(i, j)` and each truth
   value `t`, observed agreement `P(x_i = x_j | y = t)` minus the agreement
   implied by conditional independence, `p_i p_j + (1 − p_i)(1 − p_j)` with
   `p_i = P(x_i = 1 | y = t)`. Also the phi coefficient of the two judges' error
   indicators given `t`. Positive excess agreement means shared failure modes.

Output: `data/runs/<run>/results.md` (tables) and `results.json` (numbers),
committed.

## Budget

~630 input tokens per call. Honest + lazy over 160 items × 4 judges is 1,280
calls; at the gateway's listed prices that is well under one dollar in total, but
the shared $5/day cap also covers PA-3's pending 200-game run, so the full run
waits for Tyler's go-ahead. The 20-item pilot (160 calls) runs first.

## Out of scope here

The all-agree, targeted, and sycophant runs; the agent self-check prompt (open
question: the RAGTruth generators are not on the gateway, so the self-check must
come from a stand-in model).
