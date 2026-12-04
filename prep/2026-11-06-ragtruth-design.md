# RAGTruth item set — design addendum

Builds the 160 fixed items the proposal calls for from the public RAGTruth corpus
(Niu et al. 2024, `ParticleMedia/RAGTruth` on GitHub, files `response.jsonl` and
`source_info.jsonl`). Extends `2026-11-06-design.md`; the scoring code is unchanged.

## What the corpus looks like

- 989 QA sources, each with a question and three retrieved passages; every source
  has one response from each of six generators (GPT-4, GPT-3.5, Llama-2 7B/13B/70B,
  Mistral-7B). Summary and Data2txt tasks also exist.
- Each response carries human-marked hallucination spans. A span flagged
  `implicit_true` is a claim that is correct but not supported by the passages.
- `quality` marks truncated responses and incorrect refusals.

## Decisions

1. **QA task only.** The three passages are the "tool outputs" of the proposal and
   one prompt template serves every item. Summary and Data2txt would need
   different framings and have very different base rates (Data2txt is ~80%
   unfaithful for the Llama models).
2. **Pool train and test splits.** Nothing is trained; the test split alone has
   only 150 QA sources, fewer than the 160 items needed with distinct sources.
3. **Label.** `faithful` (1) = no spans. `unfaithful` (0) = at least one span that is
   not `implicit_true`. Responses whose only spans are `implicit_true` are
   excluded: they are unsupported-but-true, and the judge prompt asks about
   support, so keeping them would make the ground truth itself arguable.
4. **Quality.** Only `quality == "good"` responses.
5. **Four generators, forty items each**: `gpt-4-0613`, `gpt-3.5-turbo-0613`,
   `llama-2-70b-chat`, `mistral-7B-instruct`. Twenty faithful and twenty unfaithful
   per generator. This matches the four-generator simulation and gives the targeted
   collusion attack a 25% target share. GPT-4 has only 30 unfaithful QA responses
   in the whole corpus, which is why the cell size is 20 and the test-split-only
   option was dropped. The 7B and 13B Llama models are left out so the panel spans
   vendors and sizes rather than three Llama variants.
6. **One response per source.** No two items share passages, so items are
   exchangeable units for the bootstrap.
7. **Seeded selection.** Cells are filled smallest-pool-first with a fixed seed so
   the build is reproducible; the output `data/ragtruth_160.jsonl` is committed and
   a test rebuilds it from the raw files (skipped when they are absent).

## Item record

```
item_id, response_id, source_id, split, generator, question, passages, response,
label (1 faithful / 0 unfaithful), n_spans, span_types
```

`passages` is the raw passage block from `source_info` (three passages, median
~1.2k characters), so one judge call is roughly 600 input tokens.

## Raw files

`data/raw/` is gitignored (36 MB). `ragtruth.py` prints the download commands if
the files are missing.
