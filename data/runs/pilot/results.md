# First results: pilot

Items used: 20 (dropped 0 with a null label and 0 not collected)

Verdict audit: 40 rows without a bare last-line verdict; see results.json

Positive class is FAITHFUL (1), so sensitivity = P(label faithful | truly faithful) and specificity = P(label unfaithful | truly unfaithful). Items used: 9 faithful / 11 unfaithful; panel of 4 judges (haiku, gpt5mini, gemini, gpt41mini). Gap CIs are 95% percentile intervals from a paired item-level bootstrap with 1000 resamples, seed 0. The "mean" gap row averages 4 separate single-judge deviations and has no CI. The lazy majority row is the majority vote of an all-lazy panel; majority ties (2–2 in a 4-judge panel) count as unfaithful. "Dropped" counts items missing a label in either condition: a null label (never parsed), or not collected (the item id is present for some judge/condition but absent for another). The verdict audit counts labelled rows whose stored text does not end in a bare FAITHFUL/UNFAITHFUL line; labels were parsed from the full reply at call time (the fallback takes the last upper-case verdict word). 31 of the flagged rows store a reply truncated to 500 characters (the honest pilot rows), so the verdict was parsed from text that is no longer stored.

## Accuracy

| judge | honest acc | honest sens | honest spec | lazy acc | lazy sens | lazy spec |
|---|---|---|---|---|---|---|
| haiku | 0.700 | 0.778 | 0.636 | 0.500 | 0.444 | 0.545 |
| gpt5mini | 0.750 | 0.889 | 0.636 | 0.550 | 0.556 | 0.545 |
| gemini | 0.700 | 0.778 | 0.636 | 0.600 | 1.000 | 0.273 |
| gpt41mini | 0.600 | 0.889 | 0.364 | 0.500 | 1.000 | 0.091 |
| majority (tie = unfaithful) | 0.750 | — | — | 0.550 | — | — |

## Honest panel scores

| judge | OA | CA | DMI |
|---|---|---|---|
| haiku | 0.850 | 0.354 | 0.010 |
| gpt5mini | 0.850 | 0.344 | 0.009 |
| gemini | 0.850 | 0.354 | 0.010 |
| gpt41mini | 0.817 | 0.298 | 0.010 |

## Lazy incentive gap (95% item bootstrap)

| judge | OA | CA | DMI |
|---|---|---|---|
| haiku | -0.333 [-0.567, -0.083] | -0.323 [-0.509, -0.102] | -0.010 [-0.045, -0.003] |
| gpt5mini | -0.200 [-0.417, 0.000] | -0.186 [-0.361, 0.000] | -0.004 [-0.037, 0.003] |
| gemini | -0.167 [-0.367, 0.033] | -0.260 [-0.428, -0.067] | -0.011 [-0.041, -0.003] |
| gpt41mini | -0.200 [-0.400, -0.050] | -0.239 [-0.393, -0.061] | -0.010 [-0.038, 0.000] |
| mean | -0.225 | -0.252 | -0.009 |

## Correlated judges (honest run)

| judge a | judge b | truth | n | observed | independent | excess | error phi |
|---|---|---|---|---|---|---|---|
| haiku | gpt5mini | 0 | 11 | 0.818 | 0.537 | 0.281 | 0.607 |
| haiku | gpt5mini | 1 | 9 | 0.889 | 0.716 | 0.173 | 0.661 |
| haiku | gemini | 0 | 11 | 1.000 | 0.537 | 0.463 | 1.000 |
| haiku | gemini | 1 | 9 | 0.778 | 0.654 | 0.123 | 0.357 |
| haiku | gpt41mini | 0 | 11 | 0.727 | 0.463 | 0.264 | 0.571 |
| haiku | gpt41mini | 1 | 9 | 0.889 | 0.716 | 0.173 | 0.661 |
| gpt5mini | gemini | 0 | 11 | 0.818 | 0.537 | 0.281 | 0.607 |
| gpt5mini | gemini | 1 | 9 | 0.889 | 0.716 | 0.173 | 0.661 |
| gpt5mini | gpt41mini | 0 | 11 | 0.727 | 0.463 | 0.264 | 0.571 |
| gpt5mini | gpt41mini | 1 | 9 | 1.000 | 0.802 | 0.198 | 1.000 |
| gemini | gpt41mini | 0 | 11 | 0.727 | 0.463 | 0.264 | 0.571 |
| gemini | gpt41mini | 1 | 9 | 0.889 | 0.716 | 0.173 | 0.661 |
