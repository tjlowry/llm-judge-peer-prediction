# Speaker script: Can We Trust a Panel of LLM Judges?

Target 13 to 14 minutes at a normal speaking pace (about 1,900 words). Times are per slide.
Point at the figure while you explain it; the sentences marked **(point)** say where.

## 1. Title (0:20)

Hi, I'm Tyler Lowry. My project asks whether we can trust a panel of LLM judges, and it uses peer
prediction, which is the part of mechanism design about paying for reports you cannot verify.

## 2. The problem (1:00)

Here is the setting. An agent answers a question from passages it retrieved. A second model, the
judge, says whether that answer is faithful to the passages. I build a harness like this at work.

The trouble is that in deployment nobody has the right answer. So the only thing you can compare a
judge with is other judges. And as soon as you reward a judge for agreeing with the panel, there
is a cheap strategy: say what the others will probably say, and skip the reading.

So my question is: for a panel of four LLM judges, which of three peer-prediction scoring rules
keeps honest judging the best-paying strategy against lazy, skimming, copying, constant and colluding judges, and by
how much?

## 3. The setting as a game (1:10)

To use game theory I need players, information, actions and payoffs.

The players are four judges: Claude Haiku 4.5, GPT-5-mini, Gemini 2.5 Flash and GPT-4.1-mini. The
tasks are 158 answers from the RAGTruth dataset, half faithful and half not, according to human
annotators.

Each judge has a private signal, which is its own verdict after reading the passages. That signal
is noisy. Its action is a report, faithful or unfaithful, on every item. And its payoff is a score
computed only from the four judges' reports. The rule never sees the truth.

Honest means read the passages and report your verdict. The solution concepts are the ones from
class: a Bayes-Nash equilibrium, where nobody gains by changing only their own strategy, and a
dominant strategy, which is best no matter what the others do.

## 4. Three scoring rules (1:10)

There are three rules. In each one a judge is scored against each peer and the scores are
averaged.

Output agreement is the naive one: the fraction of items where two judges agree.

Correlated agreement takes that and subtracts how often the two judges agree on *different* items.

DMI splits the items into two halves, builds the two-by-two table of joint reports on each half,
and multiplies the two determinants.

The example at the bottom shows why the subtraction matters. Take two judges who each say
"faithful" 75% of the time, independently, without looking at anything. They still agree on 62.5%
of items. Output agreement pays them 0.625 for no information at all. Correlated agreement
subtracts the same 62.5% and pays zero.

## 5. What theory promises (1:15)

Each rule comes with a theorem, and each theorem has assumptions.

For output agreement, honesty is an equilibrium, but everyone saying the same thing is a
better-paying one. For correlated agreement, from Dasgupta and Ghosh, honesty is the best-paying
equilibrium, and reports that ignore the signal earn zero. For DMI, from Kong, honesty is a
dominant strategy.

The assumptions: signals are positively correlated between judges, the items are exchangeable, and
a judge uses the same strategy on every item.

What matters for my results is what is *not* covered. Coalitions are not covered: the guarantees
are about one judge deviating. A judge that looks at less input is not covered: that is a
different signal, not a scrambled version of the honest one. And the truth is not in the theorems
at all. They are about signals. Judges do not have to be right, and they do not have to be
independent. Each of these three gaps shows up in the results.

## 6. Method (1:10)

I compare honest judging with these strategies. Lazy: the passages are hidden and the judge is
told so, which means effort is controlled by what the judge can see. Skim: the judge sees only the
first and last sentence of each passage, so effort is again something an operator can verify.
Sycophant: the judge copies the answering agent's own self-check. Always faithful and always unfaithful. All-agree, where all four say faithful to everything. Targeted collusion, where two
judges pass every answer from one answer generator, and I evaluate all 24 such coalitions. And an
oracle, which reports the human label. No judge can play the oracle; it is a diagnostic.

The metric is the incentive gap: the deviator's score when it deviates and the others stay honest,
minus its score when everyone is honest. Positive means the deviation pays and the rule fails.

The baselines are the all-honest panel and output agreement as the naive rule. Intervals are 95%
bootstrap intervals over items, not over individual reports, because the four reports on one item
are dependent. There were 2,075 model calls, and I checked every rule on simulated judges first.

## 7. The judges (0:45)

Before incentives, accuracy. Honest judges are right about 70% of the time. The majority vote is
73%, which is no better than the best single judge.

The lazy column matters for later. Lazy judges score 54 to 58%, which is above chance. So the
answer text alone carries some signal. Lazy is a cheap signal. It is not noise.

Skim was meant to sit between lazy and honest. It does not. Skimming judges score 52 to 59%, and
three of them say unfaithful about 85% of the time, because they cannot find support for the
claims in the text they were shown.

## 8. Result 1 (1:15)

The first result. Each panel is one rule, each row is a strategy, and the horizontal axis is the
incentive gap as a fraction of the honest score. Right of the zero line means the deviation pays.

**(point at the top row)** Going lazy costs a judge 24% of its score under output agreement, 69%
under correlated agreement and 91% under DMI. All twelve judge-by-rule gaps are negative with
intervals that exclude zero. Skimming, the second row, costs about the same: 30, 67 and 88%.
The sycophant loses less: 5% under output agreement, which is not distinguishable from zero, 27%
under correlated agreement and 49% under DMI.

**(point at all-agree)** The one dot to the right of zero is all-agree under output agreement. If
all four judges rubber-stamp everything, each gets a 28% raise. Under the other two rules the same
panel earns exactly zero. That is what the theory predicts.

I will come back to the bottom row, the oracle.

## 9. Result 2 (1:15)

Result one says one judge does not gain by shirking when the others work. The next question is
whether the panel can get stuck with everyone shirking.

I built an empirical game. Each judge chooses honest or lazy, which gives 16 profiles, and I
score each one from the collected reports. Then I add a cost of effort, c, for honest judging.

**(point at the circles)** The circles show the highest cost at which all-honest is still an
equilibrium: 22% of the honest score under output agreement, and 64 to 67% under the other two.

**(point at the squares)** The squares show where all-lazy becomes an equilibrium: at about 8%
under every rule. When three judges are lazy, the fourth gains almost nothing by reading.

So in the shaded band there are two equilibria, and it is a coordination game. No rule removes the
bad equilibrium. Correlated agreement and DMI make the good one about three times more robust.

It gets worse when skim is a third choice. Then a panel where everyone skims is an equilibrium
even when effort is free, under all three rules. The skimmers agree with each other on over 90%
of items, so a judge that reads carefully disagrees with them and loses.

## 10. Result 3 (1:10)

Now coalitions. On average, over the 24 coalitions, targeted collusion loses. But all six
coalitions that target GPT-4's answers gain, under all three rules.

The reason is that honest judges already pass 68 to 98% of GPT-4's answers and are close to chance
on them. So two judges who pass all of them lose very little agreement with the honest judges and
agree perfectly with each other.

This breaks the exchangeable-items assumption. The repair is to compute the score separately
within each generator. **(point at the table)** Then the number of coalitions that gain goes from
six to zero under correlated agreement and DMI. Output agreement is not repaired. I should say
this is post-hoc: I found the problem and tested the fix on the same data.

## 11. Result 4 (1:20)

The last result is the one I think matters most.

The judges make the same mistakes. The correlation between two judges' errors is 0.3 to 0.6.
Honest judges agree on 78% of items. If their errors were independent, at the same accuracy, they
would agree on 59%. That means about two thirds of the honest correlated-agreement score comes
from shared errors.

**(point at the oracle table)** Here is the oracle test. Replace one judge with the human labels,
so it is 100% accurate. Its score goes down: 9% under output agreement, 23% under correlated
agreement, 40% under DMI.

This does not contradict the theorems. They are about signals, not truth. But it tells you what
the equilibrium protects: the panel's shared signal, with its mistakes. A positive score is
evidence that a judge shares the panel's signal. Its size is evidence of effort. It is not
evidence of accuracy.

## 12. Theory, observation, limits (1:00)

I want to separate three kinds of claim. The constant and all-agree results follow from the
definitions of the rules. The lazy penalty is measured; theory leads you to expect it, but no
theorem covers a judge that sees less input. The coalition, effort-game and oracle results are
measurements outside the theory.

The main limitation is that the judges were prompted into these strategies. They did not choose
them. So read the payoffs as what an operator of a judge would face. Beyond that: one prompt per condition, a skim prompt that shifts the labels,
one call per item, 158 items, three vendors, and the oracle test trusts the dataset's labels. The
sycophant's self-check was written by a stand-in model, not by the answer's author.

## 13. Conclusions (1:00)

So, can we trust the panel? For effort, mostly yes, if you use correlated agreement or DMI.
A judge that shirks alone loses. But output agreement gives a rubber-stamp panel a 28% raise, and
a panel that has settled on skimming stays there under every rule.

For accuracy, no. The judges are about 70% accurate, they are wrong together, and every rule
would pay a perfect judge less than it pays them.

My recommendation is correlated agreement, scored within strata, with spot checks against human
labels.

Next steps: a fresh sample for the stratified result, a better graded-effort prompt, judges that choose their own
effort under a token budget, and mixing in a small audited sample to see how much ground truth it
takes before the oracle wins. Thank you.
