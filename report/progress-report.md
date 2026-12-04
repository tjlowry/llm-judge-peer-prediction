---
geometry: margin=0.75in
fontsize: 10pt
colorlinks: true
---

```{=latex}
\begin{center}
{\large\bfseries Can We Trust a Panel of LLM Judges? Peer Prediction for Agent Answers}\\[2pt]
Tyler Lowry \textbar{} CSCE 631-D, Fall 2026 \textbar{} Progress Report
\end{center}
```

**Where things stand.** The Week 11 milestone is done: the dataset is built, the scoring rules are tested against simulation, and I have honest and lazy results on the full 160-item set rather than just a pilot.

# Changes since the proposal

The question, the three rules and the four deviation strategies are the same. What changed is mostly in the plumbing:

- **Llama is out, GPT-4.1-mini is in.** The gateway's Llama 3.2 has been down since I started collecting, so the fourth judge is GPT-4.1-mini. That leaves three vendors on the panel instead of four.
- **The lazy judge needed its own prompt.** If I just delete the passages, the judges refuse (Haiku asked for them on all 20 pilot items). The lazy prompt now says the passages are hidden and asks for a best guess. I also piloted two alternatives on 20 items: leaving the passages out without saying so made Haiku and Gemini label everything UNFAITHFUL, which is a constant report rather than a guess, so that one is dead. The skim prompt below worked.
- **A skim condition, new.** The judge sees only the first and last sentence of each passage, with `[...]` between (about 43% of the text), and is told that is all it read. Effort is still controlled by what the judge can see, so it is verifiable in a way "please be lazy" is not. In the pilot nobody refused and nobody collapsed to a constant report; accuracy was 0.50 to 0.65, between lazy and honest. Three judges leaned UNFAITHFUL (FAITHFUL on 4 of 20 items vs 11 to 15 when honest), since claims whose support got cut look unsupported. With lazy, skim and honest I now have three effort levels, which lets me check whether CA and DMI actually pay more for a more informative signal.
- **Two items dropped.** OpenAI's content filter refuses GPT-4.1-mini on two Mistral items every time, so the analysis uses 158 of 160. The other judges answered both.
- **Far fewer calls.** All-agree and targeted can be computed from the honest reports, so no calls are needed for them. About 800 remain (640 for the skim run, 160 for self-checks), well under the ~2,500 I budgeted.

# New decisions

- **Data.** 160 RAGTruth QA items: four generators (GPT-4, GPT-3.5, Llama-2-70B, Mistral-7B), 20 faithful and 20 unfaithful each, one per source document, picked by a seeded builder. Unfaithful means at least one human-marked hallucination span; items whose only spans are `implicit_true` are left out as ambiguous.
- **Rules.** Output agreement (OA); binary correlated agreement (CA, Dasgupta and Ghosh 2013) with the different-item term computed exactly; determinant mutual information (DMI, Kong 2020) on a seeded two-way split. Each has unit tests against its theoretical property on simulated judges.
- **Metric.** The incentive gap is the deviating judge's score when it alone deviates minus its score when everyone is honest, so a unilateral deviation, which is what the CA and DMI guarantees cover. Intervals come from a paired item-level bootstrap (1,000 resamples). I also report gaps relative to the honest score because DMI's raw numbers are tiny.
- **DMI.** One seeded split is the headline number, since that is what Kong analyses; an average over splits is a robustness check.
- **Targeted collusion.** Two of four judges colluding is outside the unilateral guarantees, and in simulation the sign flips with judge accuracy (positive at 0.7, negative at 0.8). I will report it as an empirical result with that caveat, not as a test of the theory.

# Results so far

**Done.** Simulated gaps (4 judges, 160 items, accuracy 0.8) come out as the theory says: lazy negative under every rule, all-agree +0.31 under OA but negative under CA and DMI, targeted about zero, sycophant negative. LLM runs: the full honest and lazy run (1,278 calls) plus three 20-item pilots.

| judge            | honest acc | lazy acc | lazy gap OA          | lazy gap CA          | lazy gap DMI            |
| :--------------- | ---------: | -------: | :------------------- | :------------------- | :---------------------- |
| Haiku 4.5        |      0.715 |    0.544 | -0.20 [-0.26, -0.13] | -0.19 [-0.25, -0.12] | -0.019 [-0.025, -0.013] |
| GPT-5-mini       |      0.709 |    0.576 | -0.22 [-0.29, -0.15] | -0.18 [-0.24, -0.13] | -0.018 [-0.025, -0.012] |
| Gemini 2.5 Flash |      0.753 |    0.551 | -0.17 [-0.25, -0.09] | -0.23 [-0.29, -0.16] | -0.021 [-0.027, -0.015] |
| GPT-4.1-mini     |      0.684 |    0.551 | -0.18 [-0.24, -0.12] | -0.18 [-0.24, -0.12] | -0.013 [-0.020, -0.007] |

Table: 158 items (79 faithful / 79 unfaithful); brackets are 95% bootstrap intervals.

- **Being lazy does not pay under any rule.** Every gap is negative and no interval touches zero. Against honest panel scores of roughly OA 0.79, CA 0.29 and DMI 0.02, the lazy penalty is about 24% under OA, 67% under CA and 85% under DMI.
- **The judges are not great at this.** Honest accuracy is 0.68 to 0.75 (majority vote 0.73; lazy majority 0.60). GPT-4.1-mini calls almost everything FAITHFUL (sensitivity 0.94, specificity 0.43). Lazy judges are only a little above chance, 0.54 to 0.58, so the answer text alone carries some signal.
- **The judges make the same mistakes.** Following the proposal feedback, I checked conditional independence on the honest run: pairwise agreement beats the independence prediction $p_i p_j + (1-p_i)(1-p_j)$ by 0.07 to 0.26 for every pair, and the phi between two judges' errors is 0.30 to 0.59. Two consequences: the bootstrap has to resample items, not reports; and a positive honest score means the rules are rewarding agreement with the panel's shared bias, so it is evidence of effort, not of accuracy.

**Not started.** The full skim run, the all-agree, targeted and sycophant conditions, the full strategy-by-rule table, and a per-generator breakdown.

# Blockers and challenges

- **No self-check in RAGTruth.** The sycophant copies the agent's self-check, which the dataset does not have. I will generate one per item with a stand-in model (GPT-4.1-mini asked whether the answer is faithful), since the original generators are not available.
- **The gateway.** Hung streams (one cost 43 minutes), sporadic 400s, the content filter, the Llama outage. A 120 s timeout, a resumable collector that skips failed items, and the panel swap handled all of it.
- **Clustered items.** Four generator clusters is too few for a cluster bootstrap, so I will show a per-generator breakdown next to the item-level intervals.

# Questions for the instructor

None right now.

# Remaining plan

- **Weeks 12-13.** Run skim on all 160 items (640 calls). Build all-agree and targeted from the honest reports. Generate self-checks and run sycophant (~160 calls). Produce the full strategy-by-rule table with intervals and relative gaps, with lazy, skim and honest as the effort axis, plus the per-generator breakdown.
- **Week 14.** Present the full incentive-gap table against each rule's guarantee.
- **Week 15.** Final report: results against theory, the correlated-judges analysis, the employer case study if it is approved, limitations (three vendors, modest accuracy, prompted laziness, 158 items), and a recommendation on which rule to use for an LLM judge panel.
- **Fallback.** Skim is the first thing to drop if budget runs short; the pilot stands on its own as a design note. If the self-check calls fail, the sycophant copies one judge's honest label. Nothing else needs the API again.
