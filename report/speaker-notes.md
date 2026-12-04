# Speaker notes: Can We Trust a Panel of LLM Judges?

For Lowry_CSCE631_Presentation.pptx. About 1,870 words, roughly 12.5 to 13 minutes. The finished video must run 12 to 15 minutes. Times are per slide.

## 1. Title (0:15)

Hi, I'm Tyler Lowry, and my project is on LLMs as judges, specifically when an LLM is used to judge another agent's output, and whether we can trust what it says.

## 2. Who checks the judge? (1:10)

This came out of a problem I ran into at work. We built a harness where an agent answers questions by making tool calls against a database, a codebase or a log search, and then a second agent, a faithfulness judge, checks that the response actually matches what came back from those tool calls. For this project I used the same setup, but with retrieved passages in place of the tool outputs.

The issue is that in production there isn't an answer key, so there's no direct way to know whether the judge got it right. The only thing to compare a judge against is other judges, and if judges are rewarded for agreeing with each other, the cheapest way to do well is to say what the others will probably say without reading anything.

My research question is on the right. I have a panel of four LLM judges and three different scoring rules, and I wanted to see which rule keeps honest judging as the best-paying strategy when a judge gets lazy, skims, copies, gives the same answer every time or colludes with another judge, and by how much.

## 3. The setting as a game (1:25)

To use game theory here I set this up as a game, with players, the information each player has, the actions they can take and their payoffs.

The players are four judges: Claude Haiku 4.5, GPT-5-mini, Gemini 2.5 Flash and GPT-4.1-mini.

The items they judge come from RAGTruth, a public dataset built for studying hallucinations. Each item has a question, some retrieved passages and an answer an LLM wrote from those passages, and human annotators marked any part of the answer the passages don't support. I used 158 of those answers, written by four different models including GPT-4 and Mistral, with half containing a hallucination and half clean. That gives me a human answer key, but the judges and the scoring rules never see it.

The information each judge has is its private signal, which is its own verdict after reading the passages, faithful or unfaithful. The other judges don't see it, and it's wrong some of the time. The action is the report the judge submits, which doesn't have to match its signal, and that's where the cheating strategies come in. The payoff is a score computed only from the four judges' reports.

Honest judging means reading the passages and reporting your actual verdict. The two solution concepts are from class: a Bayes-Nash equilibrium, where no judge can do better by changing only its own strategy, and a dominant strategy, which is the best choice regardless of what the other judges do.

## 4. Three scoring rules (1:00)

Since there's no answer key, each rule scores a judge by comparing its reports with each of the other judges and averaging.

Output agreement is the simplest. It pays for the fraction of items where two judges agree. The example at the bottom shows the problem with that: two judges who don't read anything and just say faithful 75% of the time will still agree on 62.5% of items by chance, and output agreement pays them 0.625 for it.

Correlated agreement takes the same agreement rate and subtracts how often the two judges agree on different items, which removes the chance agreement, so those two judges get zero.

DMI is the most mathematical of the three. It splits the items in half and multiplies the determinants of the two tables of joint reports, but the idea is similar, in that a judge only earns a score when its reports carry information about the other judge's reports.

## 5. What theory promises, and what it assumes (1:10)

Each rule comes with a guarantee, and they get stronger going down the table.

Under output agreement, honest reporting is an equilibrium, but everyone giving the same answer is also an equilibrium and it pays more. Under correlated agreement, from Dasgupta and Ghosh, honest reporting is the best-paying equilibrium, and reports that ignore the signal earn zero. Under DMI, from Kong, honest reporting is a dominant strategy. These guarantees rely on the judges' signals being positively correlated, the items being interchangeable, and each judge using the same strategy on every item.

The bottom of the slide lists three things the guarantees don't cover, and most of my results end up being about these. They only cover one judge deviating alone, not two judges working together. They don't cover a judge that sees less of the input, like one that never reads the passages. And they never mention the truth, since they're about judges reporting their signal, and nothing requires that signal to be correct.

## 6. Eight strategies, one metric (1:15)

On the left are the strategies I compared against honest judging. The lazy judge doesn't get the passages and is told they're missing, and the skim judge only gets the first and last sentence of each passage, so in both cases I control effort through what the judge is shown. The sycophant copies the answering agent's own self-check, and the constant strategies give the same answer on every item. All-agree has all four judges say faithful on everything, and targeted has two judges pass every answer from one particular model, which I ran for all 24 combinations of pair and target. The oracle reports the human label, which no real judge could do, so I only use it as a check on the rules.

The metric is the incentive gap, which is a judge's score when it deviates and the others stay honest, minus its score when everyone is honest. A positive gap means the deviation pays and the rule failed against it.

The baseline is the all-honest panel, with output agreement as the naive rule. The intervals are 95% bootstrap intervals resampled over items, since the four reports on the same item aren't independent. That was 2,075 model calls in total, and I checked each rule on simulated judges before running the real ones.

## 7. The judges are mediocre; lazy and skim are near chance (0:40)

Before the incentive results, this is how accurate the judges actually are. Honest judges are right about 70% of the time, and a majority vote doesn't do any better than the best single judge.

The other thing to notice is the lazy judges, the light gray bars. They never see the passages, but they're still a little above chance, so the answer text alone gives them something to go on. That matters later in the effort game. Skimming didn't help either, and came out about the same as lazy.

## 8. Result 1 (0:55)

This slide shows that a single judge can't gain by cheating while the others stay honest, under any of the three rules. Bars to the left mean the cheating judge loses score.

The clearest case is the lazy judge in the top row, which loses 24% of its score under output agreement, 69% under correlated agreement and 91% under DMI. Every other single-judge strategy loses too.

The one bar to the right is the exception. That's the whole panel saying faithful to everything, which gets a 28% raise under output agreement and nothing under the other two rules. That's the weakness in output agreement that the theory predicted.

## 9. Result 2 (1:10)

Result 1 assumes the other judges stay honest. This slide looks at whether the whole panel can end up lazy together once reading the passages has a cost, like compute or tokens.

The left end of each bar is where all-lazy becomes an equilibrium, which happens once effort costs about 8% of the honest score under every rule, since once three judges are lazy the fourth gets almost nothing from reading. That means there's a good equilibrium and a bad one, and none of the rules gets rid of the bad one.

Where the rules differ is the right end of each bar, which is how long the good equilibrium holds. All-honest lasts up to 22% under output agreement, but around 65% under correlated agreement and DMI.

Skimming is worse still, since a panel where everyone skims is stable even when effort is free.

## 10. Result 3 (0:55)

This slide is about two judges colluding. On average it doesn't pay, but every pair that agrees to pass all of GPT-4's answers comes out ahead, under all three rules, because the honest judges already pass most of those answers and the colluders give up almost nothing.

That works because the theory assumes all items are interchangeable, and answers from different models aren't. The table on the right shows that scoring each model's answers separately fixes it for correlated agreement and DMI, though I found the problem and tested the fix on the same data, so it still needs a new sample to confirm.

## 11. Result 4 (1:05)

This last result is the one that matters most for how I'd use judges at work. The judges tend to make the same mistakes, and about two thirds of the honest correlated agreement score comes from those shared mistakes rather than from getting things right.

To test what that means, I replaced one judge with the human labels, so it's always right. As the cards on the right show, its score went down under all three rules, by as much as 40% under DMI.

The scores reward effort and agreeing with the rest of the panel, but not accuracy, and a perfectly accurate judge would get paid less than the judges I have.

## 12. Theory, observation, limits (0:55)

The results aren't all the same kind of evidence. The constant and all-agree results follow directly from how the rules are defined. The lazy penalty is measured, and the theory points that way but doesn't actually cover it. The collusion, effort game and oracle results are measurements outside what the theory says anything about.

The biggest limitation is that the judges were prompted into each strategy rather than choosing it, so the payoffs are best read as what someone operating a judge would face. It's also a small study, with 158 items, one prompt per condition, one call per item and three vendors. The oracle test assumes RAGTruth's labels are correct, and the sycophant's self-check came from a stand-in model rather than the model that wrote the answer.

## 13. Can we trust the panel? (1:10)

To answer the title question, for effort the panel is mostly trustworthy under correlated agreement or DMI, since a judge that slacks off alone loses. Output agreement still rewards a rubber-stamp panel, though, and an all-skim panel is stable under every rule.

For accuracy it isn't. The judges are about 70% accurate, they're wrong in the same places, and every rule would pay a perfect judge less than them.

What I'd recommend, and what I'd bring back to the harness at work, is correlated agreement scored separately within groups of items, along with human spot checks. I'd pick it over DMI because DMI's scores are much smaller and noisier, and I'd start the spot checks on items where the judges split, since the majority is only right 60% of the time on those.

For next steps, I'd want to confirm the stratified scoring result on a fresh sample, write a skim prompt that doesn't bias the label, let judges choose their own effort under a token budget, and test how much human-labeled data it takes before a perfect judge starts coming out ahead. Thanks.
