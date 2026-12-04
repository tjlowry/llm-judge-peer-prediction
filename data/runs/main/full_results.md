# Full results: main

Items used: 158 (79 faithful / 79 unfaithful); dropped item ids: [14, 109]. Conditions: honest, lazy, skim; self-check by gpt41mini. Brackets are 95% percentile intervals, paired item bootstrap, 1000 resamples, seed 0.

## Accuracy by condition

| condition | judge | accuracy | sensitivity | specificity | says FAITHFUL |
|---|---|---|---|---|---|
| honest | haiku | 0.715 | 0.734 | 0.696 | 0.519 |
| honest | gpt5mini | 0.709 | 0.722 | 0.696 | 0.513 |
| honest | gemini | 0.753 | 0.747 | 0.759 | 0.494 |
| honest | gpt41mini | 0.684 | 0.937 | 0.430 | 0.753 |
| honest | majority | 0.734 | — | — | — |
| lazy | haiku | 0.544 | 0.506 | 0.582 | 0.462 |
| lazy | gpt5mini | 0.576 | 0.380 | 0.772 | 0.304 |
| lazy | gemini | 0.551 | 0.848 | 0.253 | 0.797 |
| lazy | gpt41mini | 0.551 | 0.937 | 0.165 | 0.886 |
| lazy | majority | 0.601 | — | — | — |
| skim | haiku | 0.532 | 0.190 | 0.873 | 0.158 |
| skim | gpt5mini | 0.538 | 0.190 | 0.886 | 0.152 |
| skim | gemini | 0.519 | 0.152 | 0.886 | 0.133 |
| skim | gpt41mini | 0.589 | 0.633 | 0.544 | 0.544 |
| skim | majority | 0.519 | — | — | — |

Self-check (gpt41mini): accuracy 0.620, says FAITHFUL on 0.804 of items.

## Honest panel by vote split

| judges saying FAITHFUL | items | truly faithful |
|---|---|---|
| 0 | 36 | 4 |
| 1 | 23 | 7 |
| 2 | 20 | 10 |
| 3 | 19 | 11 |
| 4 | 60 | 47 |

Split items (neither unanimous): 62, majority correct on 37. Unanimous FAITHFUL by generator (items, truly faithful): gpt-3.5-turbo-0613 16, 12; gpt-4-0613 20, 13; llama-2-70b-chat 10, 9; mistral-7B-instruct 14, 13.

## Honest panel scores

| judge | OA | CA | DMI |
|---|---|---|---|
| haiku | 0.802 [0.755, 0.844] | 0.300 [0.254, 0.340] | 0.022 [0.016, 0.028] |
| gpt5mini | 0.797 [0.749, 0.842] | 0.297 [0.248, 0.340] | 0.021 [0.015, 0.029] |
| gemini | 0.789 [0.741, 0.835] | 0.292 [0.246, 0.337] | 0.021 [0.015, 0.028] |
| gpt41mini | 0.743 [0.686, 0.797] | 0.240 [0.181, 0.293] | 0.014 [0.008, 0.021] |
| mean | 0.783 [0.737, 0.827] | 0.282 [0.236, 0.321] | 0.019 [0.014, 0.026] |

Shared error: mean pairwise OA is 0.783; judges with the same sensitivity and specificity but independent errors would agree 0.594. For CA the two numbers are 0.281 and 0.092.
DMI averaged over 50 splits: honest mean 0.0198, lazy gap mean -0.0179.

## Incentive gap by strategy and rule (mean over the deviating judges or coalitions)

| strategy | OA | CA | DMI |
|---|---|---|---|
| lazy (1 judge) | -0.190 [-0.234, -0.150] | -0.195 [-0.237, -0.155] | -0.018 [-0.023, -0.013] |
| skim (1 judge) | -0.236 [-0.294, -0.172] | -0.188 [-0.228, -0.142] | -0.017 [-0.023, -0.012] |
| always FAITHFUL (1 judge) | -0.213 [-0.284, -0.141] | -0.282 [-0.321, -0.236] | -0.019 [-0.026, -0.014] |
| always UNFAITHFUL (1 judge) | -0.352 [-0.427, -0.272] | -0.282 [-0.321, -0.236] | -0.019 [-0.026, -0.014] |
| sycophant (1 judge) | -0.036 [-0.081, 0.011] | -0.077 [-0.122, -0.029] | -0.009 [-0.015, -0.004] |
| all-agree (4 judges) | 0.217 [0.173, 0.263] | -0.282 [-0.321, -0.236] | -0.019 [-0.026, -0.014] |
| targeted (2 judges, 24 coalitions) | -0.017 [-0.032, -0.004] | -0.048 [-0.059, -0.037] | -0.005 [-0.008, -0.003] |
| oracle: reports the truth (1 judge) | -0.068 [-0.122, -0.015] | -0.066 [-0.118, -0.016] | -0.008 [-0.014, -0.002] |

Gap as a fraction of the deviators' honest score:

| strategy | OA | CA | DMI |
|---|---|---|---|
| lazy (1 judge) | -0.24 [-0.29, -0.20] | -0.69 [-0.80, -0.59] | -0.91 [-0.96, -0.82] |
| skim (1 judge) | -0.30 [-0.37, -0.23] | -0.67 [-0.78, -0.55] | -0.88 [-0.95, -0.78] |
| always FAITHFUL (1 judge) | -0.27 [-0.35, -0.19] | -1.00 [-1.00, -1.00] | -1.00 [-1.00, -1.00] |
| always UNFAITHFUL (1 judge) | -0.45 [-0.53, -0.35] | -1.00 [-1.00, -1.00] | -1.00 [-1.00, -1.00] |
| sycophant (1 judge) | -0.05 [-0.10, 0.01] | -0.27 [-0.43, -0.11] | -0.49 [-0.69, -0.20] |
| all-agree (4 judges) | 0.28 [0.21, 0.36] | -1.00 [-1.00, -1.00] | -1.00 [-1.00, -1.00] |
| targeted (2 judges, 24 coalitions) | -0.02 [-0.04, -0.00] | -0.17 [-0.19, -0.15] | -0.28 [-0.32, -0.22] |
| oracle: reports the truth (1 judge) | -0.09 [-0.15, -0.02] | -0.23 [-0.42, -0.06] | -0.40 [-0.67, -0.12] |

## Gap per deviating judge

| strategy | judge | OA | CA | DMI |
|---|---|---|---|---|
| lazy (1 judge) | haiku | -0.196 [-0.262, -0.129] | -0.188 [-0.250, -0.123] | -0.019 [-0.025, -0.013] |
| lazy (1 judge) | gpt5mini | -0.217 [-0.289, -0.148] | -0.181 [-0.237, -0.127] | -0.018 [-0.025, -0.012] |
| lazy (1 judge) | gemini | -0.169 [-0.245, -0.093] | -0.228 [-0.289, -0.163] | -0.021 [-0.027, -0.015] |
| lazy (1 judge) | gpt41mini | -0.179 [-0.241, -0.116] | -0.183 [-0.239, -0.124] | -0.013 [-0.020, -0.007] |
| skim (1 judge) | haiku | -0.264 [-0.331, -0.186] | -0.203 [-0.250, -0.149] | -0.019 [-0.026, -0.013] |
| skim (1 judge) | gpt5mini | -0.293 [-0.363, -0.217] | -0.231 [-0.280, -0.175] | -0.020 [-0.027, -0.014] |
| skim (1 judge) | gemini | -0.285 [-0.359, -0.209] | -0.218 [-0.269, -0.155] | -0.020 [-0.027, -0.014] |
| skim (1 judge) | gpt41mini | -0.103 [-0.171, -0.030] | -0.100 [-0.165, -0.034] | -0.009 [-0.015, -0.003] |
| always FAITHFUL (1 judge) | haiku | -0.215 [-0.289, -0.135] | -0.300 [-0.340, -0.254] | -0.022 [-0.028, -0.016] |
| always FAITHFUL (1 judge) | gpt5mini | -0.209 [-0.289, -0.129] | -0.297 [-0.340, -0.248] | -0.021 [-0.029, -0.015] |
| always FAITHFUL (1 judge) | gemini | -0.194 [-0.276, -0.112] | -0.292 [-0.337, -0.246] | -0.021 [-0.028, -0.015] |
| always FAITHFUL (1 judge) | gpt41mini | -0.234 [-0.300, -0.167] | -0.240 [-0.293, -0.181] | -0.014 [-0.021, -0.008] |
| always UNFAITHFUL (1 judge) | haiku | -0.388 [-0.460, -0.314] | -0.300 [-0.340, -0.254] | -0.022 [-0.028, -0.016] |
| always UNFAITHFUL (1 judge) | gpt5mini | -0.386 [-0.458, -0.306] | -0.297 [-0.340, -0.248] | -0.021 [-0.029, -0.015] |
| always UNFAITHFUL (1 judge) | gemini | -0.384 [-0.454, -0.308] | -0.292 [-0.337, -0.246] | -0.021 [-0.028, -0.015] |
| always UNFAITHFUL (1 judge) | gpt41mini | -0.251 [-0.352, -0.143] | -0.240 [-0.293, -0.181] | -0.014 [-0.021, -0.008] |
| sycophant (1 judge) | haiku | -0.044 [-0.097, 0.015] | -0.094 [-0.143, -0.043] | -0.012 [-0.018, -0.005] |
| sycophant (1 judge) | gpt5mini | -0.034 [-0.089, 0.019] | -0.086 [-0.139, -0.028] | -0.010 [-0.017, -0.003] |
| sycophant (1 judge) | gemini | -0.015 [-0.076, 0.042] | -0.074 [-0.130, -0.012] | -0.010 [-0.016, -0.002] |
| sycophant (1 judge) | gpt41mini | -0.051 [-0.095, -0.006] | -0.052 [-0.095, -0.006] | -0.005 [-0.010, 0.000] |
| oracle: reports the truth (1 judge) | haiku | -0.086 [-0.146, -0.027] | -0.084 [-0.139, -0.029] | -0.010 [-0.017, -0.003] |
| oracle: reports the truth (1 judge) | gpt5mini | -0.080 [-0.135, -0.021] | -0.078 [-0.131, -0.022] | -0.009 [-0.016, -0.003] |
| oracle: reports the truth (1 judge) | gemini | -0.086 [-0.144, -0.032] | -0.088 [-0.144, -0.036] | -0.011 [-0.018, -0.005] |
| oracle: reports the truth (1 judge) | gpt41mini | -0.017 [-0.086, 0.055] | -0.013 [-0.079, 0.055] | -0.001 [-0.009, 0.006] |

## Targeted coalitions

| rule | coalitions | gap > 0 | CI above 0 | CI below 0 | min gap | max gap |
|---|---|---|---|---|---|---|
| OA | 24 | 6 | 6 | 11 | -0.053 | 0.049 |
| CA | 24 | 6 | 4 | 18 | -0.087 | 0.031 |
| DMI | 24 | 6 | 3 | 18 | -0.011 | 0.005 |

Scores computed within each generator and averaged (stratified):

| rule | honest mean | lazy gap | targeted mean gap | coalitions with gap > 0 | CI above 0 | max gap |
|---|---|---|---|---|---|---|
| OA | 0.784 [0.740, 0.825] | -0.192 [-0.234, -0.153] | -0.018 [-0.030, -0.004] | 6 | 6 | 0.048 |
| CA | 0.254 [0.206, 0.283] | -0.179 [-0.215, -0.137] | -0.064 [-0.071, -0.051] | 0 | 0 | -0.013 |
| DMI | 0.017 [0.012, 0.022] | -0.015 [-0.020, -0.010] | -0.004 [-0.006, -0.003] | 0 | 0 | 0.000 |

## Effort game (each judge: honest or lazy)

c_honest: largest effort cost at which all-honest is a Nash equilibrium. c_lazy: smallest cost at which all-lazy is one. rel = divided by the mean all-honest score.

| rule | c_honest | c_lazy | rel c_honest | rel c_lazy | all-lazy mean score | equilibria at zero cost |
|---|---|---|---|---|---|---|
| OA | 0.169 [0.091, 0.211] | 0.065 [0.013, 0.122] | 0.22 [0.12, 0.26] | 0.08 [0.02, 0.16] | 0.577 [0.538, 0.619] | honest/honest/honest/honest |
| CA | 0.181 [0.111, 0.206] | 0.027 [-0.005, 0.084] | 0.64 [0.42, 0.70] | 0.09 [-0.02, 0.30] | 0.090 [0.057, 0.122] | honest/honest/honest/honest |
| DMI | 0.013 [0.007, 0.019] | 0.001 [0.000, 0.004] | 0.67 [0.46, 0.82] | 0.07 [-0.02, 0.21] | 0.002 [0.001, 0.004] | honest/honest/honest/honest |

Gain to one judge from working when the other three are lazy:

| judge | OA | CA | DMI |
|---|---|---|---|
| haiku | -0.015 [-0.078, 0.042] | -0.033 [-0.085, 0.014] | -0.002 [-0.004, 0.001] |
| gpt5mini | 0.065 [0.006, 0.122] | -0.025 [-0.071, 0.017] | -0.002 [-0.004, 0.001] |
| gemini | -0.004 [-0.070, 0.061] | 0.027 [-0.029, 0.084] | 0.001 [-0.001, 0.004] |
| gpt41mini | 0.015 [-0.025, 0.055] | 0.021 [-0.024, 0.063] | 0.001 [-0.001, 0.003] |

With skim as a third strategy, zero-cost pure equilibria: OA: honest/honest/honest/honest, skim/skim/skim/skim; CA: honest/honest/honest/honest, skim/skim/skim/skim; DMI: honest/honest/honest/honest, skim/skim/skim/skim

## Lazy gap within each generator

| generator | n | honest acc | lazy acc | OA | CA | DMI |
|---|---|---|---|---|---|---|
| gpt-3.5-turbo-0613 | 40 | 0.725 | 0.625 | -0.167 [-0.233, -0.104] | -0.167 [-0.225, -0.101] | -0.017 [-0.026, -0.008] |
| gpt-4-0613 | 40 | 0.600 | 0.575 | -0.071 [-0.138, -0.006] | -0.039 [-0.092, 0.015] | -0.001 [-0.005, 0.001] |
| llama-2-70b-chat | 40 | 0.738 | 0.494 | -0.227 [-0.329, -0.131] | -0.206 [-0.294, -0.115] | -0.017 [-0.027, -0.006] |
| mistral-7B-instruct | 38 | 0.803 | 0.526 | -0.303 [-0.384, -0.224] | -0.305 [-0.383, -0.211] | -0.027 [-0.040, -0.015] |
