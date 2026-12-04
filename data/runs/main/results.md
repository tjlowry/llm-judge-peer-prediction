# First results: main

Items used: 158 (dropped 0 with a null label and 2 not collected)

Verdict audit: 80 rows without a bare last-line verdict; see results.json

Positive class is FAITHFUL (1), so sensitivity = P(label faithful | truly faithful) and specificity = P(label unfaithful | truly unfaithful). Items used: 79 faithful / 79 unfaithful; panel of 4 judges (haiku, gpt5mini, gemini, gpt41mini). Gap CIs are 95% percentile intervals from a paired item-level bootstrap with 1000 resamples, seed 0. The "mean" gap row averages 4 separate single-judge deviations and has no CI. The lazy majority row is the majority vote of an all-lazy panel; majority ties (2–2 in a 4-judge panel) count as unfaithful. "Dropped" counts items missing a label in either condition: a null label (never parsed), or not collected (the item id is present for some judge/condition but absent for another). The verdict audit counts labelled rows whose stored text does not end in a bare FAITHFUL/UNFAITHFUL line; labels were parsed from the full reply at call time (the fallback takes the last upper-case verdict word).

## Accuracy

| judge | honest acc | honest sens | honest spec | lazy acc | lazy sens | lazy spec |
|---|---|---|---|---|---|---|
| haiku | 0.715 | 0.734 | 0.696 | 0.544 | 0.506 | 0.582 |
| gpt5mini | 0.709 | 0.722 | 0.696 | 0.576 | 0.380 | 0.772 |
| gemini | 0.753 | 0.747 | 0.759 | 0.551 | 0.848 | 0.253 |
| gpt41mini | 0.684 | 0.937 | 0.430 | 0.551 | 0.937 | 0.165 |
| majority (tie = unfaithful) | 0.734 | — | — | 0.601 | — | — |

## Honest panel scores

| judge | OA | CA | DMI |
|---|---|---|---|
| haiku | 0.802 | 0.300 | 0.022 |
| gpt5mini | 0.797 | 0.297 | 0.021 |
| gemini | 0.789 | 0.292 | 0.021 |
| gpt41mini | 0.743 | 0.240 | 0.014 |

## Lazy incentive gap (95% item bootstrap)

| judge | OA | CA | DMI |
|---|---|---|---|
| haiku | -0.196 [-0.262, -0.129] | -0.188 [-0.250, -0.123] | -0.019 [-0.025, -0.013] |
| gpt5mini | -0.217 [-0.289, -0.148] | -0.181 [-0.237, -0.127] | -0.018 [-0.025, -0.012] |
| gemini | -0.169 [-0.245, -0.093] | -0.228 [-0.289, -0.163] | -0.021 [-0.027, -0.015] |
| gpt41mini | -0.179 [-0.241, -0.116] | -0.183 [-0.239, -0.124] | -0.013 [-0.020, -0.007] |
| mean | -0.190 | -0.195 | -0.018 |

## Correlated judges (honest run)

| judge a | judge b | truth | n | observed | independent | excess | error phi |
|---|---|---|---|---|---|---|---|
| haiku | gpt5mini | 0 | 79 | 0.823 | 0.577 | 0.246 | 0.581 |
| haiku | gpt5mini | 1 | 79 | 0.810 | 0.604 | 0.206 | 0.521 |
| haiku | gemini | 0 | 79 | 0.835 | 0.602 | 0.234 | 0.594 |
| haiku | gemini | 1 | 79 | 0.810 | 0.616 | 0.195 | 0.506 |
| haiku | gpt41mini | 0 | 79 | 0.734 | 0.473 | 0.261 | 0.574 |
| haiku | gpt41mini | 1 | 79 | 0.797 | 0.705 | 0.093 | 0.432 |
| gpt5mini | gemini | 0 | 79 | 0.835 | 0.602 | 0.234 | 0.594 |
| gpt5mini | gemini | 1 | 79 | 0.823 | 0.609 | 0.213 | 0.548 |
| gpt5mini | gpt41mini | 0 | 79 | 0.734 | 0.473 | 0.261 | 0.574 |
| gpt5mini | gpt41mini | 1 | 79 | 0.759 | 0.693 | 0.066 | 0.302 |
| gemini | gpt41mini | 0 | 79 | 0.620 | 0.464 | 0.156 | 0.370 |
| gemini | gpt41mini | 1 | 79 | 0.810 | 0.716 | 0.095 | 0.446 |
