# Can We Trust a Panel of LLM Judges? Peer Prediction for Agent Answers

CSCE 631-D course project (Tyler Lowry, Fall 2026). Four LLM judges label agent
answers as faithful or unfaithful to the retrieved passages, and are paid only by how
their labels compare to each other's. The project measures, for three peer-prediction
scoring rules, the *incentive gap* between the honest baseline and four concrete
deviations from it (lazy, all-agree, targeted, sycophant).

## Implemented so far

Scoring rules, the incentive-gap measurement with an item-level bootstrap, a
simulated judge panel whose tests check each rule against its theoretical guarantee,
and the fixed 160-item RAGTruth set, plus the LLM-judge client, the resumable
collection CLI and first-results analysis. See `prep/2026-11-06-design.md`
for the definitions and decisions and `prep/2026-11-06-ragtruth-design.md` for how
the items were chosen.

| Module | Contents |
|---|---|
| `src/scoring.py` | output agreement, correlated agreement, DMI; `panel_scores(X, rule)` |
| `src/simulate.py` | `make_world(...)` and the strategies `honest`, `lazy`, `all_agree`, `targeted`, `sycophant` |
| `src/incentive_gap.py` | `incentive_gap(...)` and `bootstrap_gap(...)` |
| `src/judges.py` | TAMU gateway client, judge prompts (honest, lazy, lazy_unannounced, skim), `skim_passages`, verdict parser, default 4-model panel |
| `src/run_judges.py` | resumable collection CLI: one `data/runs/<run>/<condition>_<judge>.jsonl` per (condition, judge) |
| `src/analyze.py` | first-results tables (accuracy, honest scores, lazy gaps, correlations) from a run; writes `results.md` and `results.json` |
| `src/simulated_gaps.py` | simulated strategies x rules incentive-gap table with CIs; writes `data/simulated_gaps.md` |
| `src/attacks.py` | deviations built from collected reports: `swap` (lazy, skim), `constant`, `targeted`, `copy_signal` |
| `src/full_analysis.py` | every strategy under every rule with paired item-bootstrap CIs, the honest/lazy effort game, stratified scoring, per-generator gaps; writes `full_results.md` and `full_results.json` |
| `src/figures.py` | report figures from `full_results.json` into `report/figures/` (needs matplotlib) |
| `src/ragtruth.py` | builds `data/ragtruth_160.jsonl`: 4 generators x (20 faithful + 20 unfaithful) QA items, one per source |

## Run

```bash
uv sync
uv run pytest -q
```

`data/ragtruth_160.jsonl` is committed. To rebuild it from the raw corpus (36 MB, not
committed), download the two files and run the builder; the test suite then checks
that the rebuild matches the committed file.

```bash
mkdir -p data/raw
curl -sSL -o data/raw/response.jsonl https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/response.jsonl
curl -sSL -o data/raw/source_info.jsonl https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/source_info.jsonl
PYTHONPATH=src uv run python src/ragtruth.py
```

Example: the gap for an all-agree panel under correlated agreement, with a 95% CI.

```bash
PYTHONPATH=src uv run python -c "
from simulate import make_world, honest, all_agree
from incentive_gap import bootstrap_gap
w = make_world(4, 160, sensitivity=0.8, specificity=0.8, seed=0)
print(bootstrap_gap(honest(w).reports, all_agree(w), 'ca', n_boot=1000))
"
```

## Run the judges

The gateway credentials live in `.env` at the repo root (`TAMU_API_KEY` and
`CF_COOKIE`); the client loads it automatically. Never commit it or print its values.

Pilot (20 items x 2 conditions x 4 judges = 160 calls):

```bash
PYTHONPATH=src uv run python src/run_judges.py --run pilot --conditions honest,lazy --items 0:20
```

Full run (160 items, gated on the shared daily budget):

```bash
PYTHONPATH=src uv run python src/run_judges.py --run main --conditions honest,lazy
```

Analysis (writes `data/runs/<run>/results.md` and `results.json`):

```bash
PYTHONPATH=src uv run python src/analyze.py --run pilot --n-boot 1000
```

Runs resume: finished items are skipped. An item whose call keeps failing is skipped
with a `SKIP` line (rerun to retry it); three consecutive failed items stop that judge's
pair with `FAILED`. `meta.json` refuses a run directory started on a different item
file unless `--force` is given, and records every invocation under `history`.
`analyze.py` reads the panel from the run's `meta.json` unless `--judges` is given. The gateway caches identical requests, so a
deliberate repeat of a run must use a new `--run` label. Token counts: Haiku reasons
briefly before its verdict (a few hundred completion tokens per call); the ~5-token
figure in the judges-design table came from a one-word smoke prompt.

## Progress report

`report/progress-report.md` (Week 11). Render with
`cd report && pandoc progress-report.md -H header.tex -o progress-report.pdf --pdf-engine=xelatex`.

## Results so far

- Simulated incentive gaps: `data/simulated_gaps.md` (regenerate with
  `PYTHONPATH=src uv run python src/simulated_gaps.py`).
- 20-item honest/lazy pilot: `data/runs/pilot/results.md`.
- Full 160-item honest/lazy run: `data/runs/main/results.md` (158 items; honest
  gpt-4.1-mini items 14 and 109 are refused by OpenAI's content filter behind the
  gateway on every attempt, so those two items are dropped from the analysis).
- Unannounced-lazy pilot (`lazy_unannounced`: passages omitted without saying so):
  `data/runs/pilot-unannounced/`. Not used; Haiku and Gemini label every item UNFAITHFUL
  because no passages were given, so it is a constant report, not a lazy guess.
- Skim pilot (`skim`: first and last sentence of each passage, `[...]` between, judge told
  it only skimmed): `data/runs/pilot-skim/`. Works: no refusals, no constant report,
  accuracy between lazy and honest, leans UNFAITHFUL. Candidate graded-effort condition.

## Final report and slides

Everything below runs from the committed reports; no model calls.

```bash
PYTHONPATH=src uv run python src/full_analysis.py --run main     # data/runs/main/full_results.{md,json}
PYTHONPATH=src uv run python src/figures.py --run main           # report/figures/fig_*.pdf
cd report && latexmk -pdf final-report.tex && latexmk -pdf slides.tex
```

`report/final-report.tex` is the paper, `report/slides.tex` the deck, `report/slides-script.md` the
speaker script. `full_analysis.py` also picks up two more conditions from the same run directory,
both collected for `main` on 2026-12-03: `skim` for all four judges, and `selfcheck` for `gpt41mini`
(the stand-in agent self-check that the sycophant copies). A condition with fewer than half the
items is ignored. To collect them for a new run:

```bash
PYTHONPATH=src uv run python src/run_judges.py --run main --conditions skim
PYTHONPATH=src uv run python src/run_judges.py --run main --conditions selfcheck --judges gpt41mini
```
