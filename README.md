# Can We Trust a Panel of LLM Judges? Peer Prediction for Agent Answers

Final project for CSCE 631-D (Intelligent Agents, Texas A&M, Fall 2026), by Tyler Lowry.

When an LLM judge grades an agent's answer and nobody has the right answer, the only thing you can
check the judge against is other judges. Peer prediction is the part of mechanism design that says
how to score such reports so that careful, honest judging pays best. I tested three of its scoring
rules on a panel of four LLM judges.

- The paper is [report/final-report.pdf](report/final-report.pdf).
- The slides are [report/slides.pdf](report/slides.pdf).
- The tag `final-report` marks the code and data behind the numbers in the paper.

## What I did

Four judges (Claude Haiku 4.5, GPT-5-mini, Gemini 2.5 Flash, GPT-4.1-mini) labeled 158 answers from
the RAGTruth dataset as faithful or unfaithful to their source passages. Each judge is scored only
from how its labels compare with the other judges' labels. The three rules are output agreement,
correlated agreement and DMI.

For each rule I measured the incentive gap: how much a judge gains or loses by leaving honest
judging for another strategy. The strategies are not reading the passages (lazy), reading only the
first and last sentence of each passage (skim), copying the agent's own self-check (sycophant),
always giving the same answer, the whole panel agreeing on one answer, and two judges colluding.

## What I found

- A judge that cuts corners alone loses under all three rules. It loses far more under correlated
  agreement and DMI than under output agreement.
- Output agreement pays a panel that rubber-stamps everything 28% more than an honest panel. The
  other two rules pay that panel zero.
- A panel where every judge is lazy, or every judge skims, can be a stable outcome under every rule.
- Two judges can profit by passing every answer from a generator the panel already favors. Scoring
  each generator's items separately removes that profit under correlated agreement and DMI.
- The judges are about 70% accurate and make the same mistakes. Every rule would pay a perfectly
  accurate judge less than it pays them. The scores reward effort and agreement, not accuracy.

## Setup

You need [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer.

```bash
uv sync
uv run pytest -q
```

## Reproduce the tables and figures

Every judge reply is saved in `data/runs/main/`, so this needs no model calls and gives the same
numbers every time.

```bash
PYTHONPATH=src uv run python src/simulated_gaps.py            # check on simulated judges
PYTHONPATH=src uv run python src/analyze.py --run main        # pairwise correlations
PYTHONPATH=src uv run python src/full_analysis.py --run main  # every table in the paper
PYTHONPATH=src uv run python src/figures.py --run main        # figures in report/figures/
```

The results land in `data/runs/main/full_results.md` and `full_results.json`.

To rebuild the PDFs (needs LaTeX):

```bash
cd report
latexmk -pdf final-report.tex
latexmk -pdf slides.tex
```

## Collect new judge reports

This step calls the models through the TAMU AI gateway. Put `TAMU_API_KEY` and `CF_COOKIE` in a
`.env` file in the repo root. That file is ignored by git; do not commit it.

```bash
PYTHONPATH=src uv run python src/run_judges.py --run my-run --conditions honest,lazy,skim
PYTHONPATH=src uv run python src/run_judges.py --run my-run --conditions selfcheck --judges gpt41mini
```

A few things to know:

- Use a new `--run` name each time. The gateway caches identical requests, and the run name is part
  of every prompt.
- A run can be stopped and restarted. Items that are already done are skipped.
- New reports will not match mine exactly. The models are hosted and can change, and no temperature
  or seed is sent.
- OpenAI's content filter refuses two of the 160 items for GPT-4.1-mini (ids 14 and 109), so the
  analysis uses 158.

## What is in the repo

| Path | Contents |
|---|---|
| `src/scoring.py` | the three scoring rules |
| `src/incentive_gap.py` | the incentive gap and its bootstrap interval |
| `src/simulate.py`, `src/simulated_gaps.py` | simulated judges used to check the rules against theory |
| `src/ragtruth.py` | builds the 160-item set from RAGTruth |
| `src/judges.py`, `src/run_judges.py` | the gateway client, the prompts, and the collection script |
| `src/attacks.py` | the strategies that are computed from collected reports |
| `src/analyze.py`, `src/full_analysis.py` | the analysis behind the paper |
| `src/figures.py` | the figures |
| `tests/` | 106 tests |
| `data/ragtruth_160.jsonl` | the items |
| `data/runs/main/` | every judge reply, the prompts (`meta.json`) and the results |
| `data/runs/pilot*/` | three 20-item pilots, not used in the results |
| `report/` | the paper, the slides, the speaker script and the progress report |
| `prep/` | my design notes from before the experiments |

`data/ragtruth_160.jsonl` is committed. To rebuild it from the raw RAGTruth files:

```bash
mkdir -p data/raw
curl -sSL -o data/raw/response.jsonl https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/response.jsonl
curl -sSL -o data/raw/source_info.jsonl https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/source_info.jsonl
PYTHONPATH=src uv run python src/ragtruth.py
```
