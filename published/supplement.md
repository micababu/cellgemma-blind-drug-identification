# Supplementary results · A549 at 0.5 µM

The scoring software ranked 12 candidates independently for each predicted drug. Each triplet counts eligible draws from P0, P1 and P2. A zero in any position prevents an aggregate prediction. The gap is first minus second.

## 8,192 tokens

| Predicted drug | Contributions | First | Second | Third | True rank | True ρ | Best competitor | Competitor ρ | Gap | Right class |
|---|---|---|---|---|---:|---:|---|---:|---:|---|
| Bortezomib | 0 / 0 / 0 | — | — | — | — | — | — | — | — | — |
| Ixazomib | 1 / 1 / 0 | — | — | — | — | — | — | — | — | — |
| Trametinib | 2 / 2 / 2 | Binimetinib | Trametinib | Dabrafenib | 2 | 0.43730 | Binimetinib | 0.44566 | 0.00836 | True |
| Binimetinib | 1 / 0 / 1 | — | — | — | — | — | — | — | — | — |
| Dabrafenib | 2 / 2 / 2 | Binimetinib | Dabrafenib | Trametinib | 2 | 0.37987 | Binimetinib | 0.38252 | 0.00265 | False |
| Encorafenib | 2 / 2 / 2 | Binimetinib | Dabrafenib | Trametinib | 11 | 0.00631 | Binimetinib | 0.35820 | 0.00328 | False |
| Capivasertib | 2 / 2 / 1 | Binimetinib | Dabrafenib | Trametinib | 6 | 0.22518 | Binimetinib | 0.35684 | 0.01090 | False |
| Ipatasertib | 1 / 2 / 1 | Binimetinib | Trametinib | Dabrafenib | 10 | 0.07053 | Binimetinib | 0.36305 | 0.02519 | False |
| AZD-8055 | 1 / 2 / 2 | Binimetinib | Dabrafenib | Trametinib | 9 | 0.10609 | Binimetinib | 0.37539 | 0.00638 | False |
| Sapanisertib | 0 / 0 / 0 | — | — | — | — | — | — | — | — | — |
| Pemigatinib | 0 / 0 / 0 | — | — | — | — | — | — | — | — | — |
| Futibatinib | 0 / 0 / 0 | — | — | — | — | — | — | — | — | — |

| Pair | Correct sum | Swapped sum | Margin | Result |
|---|---:|---:|---:|---|
| Bortezomib / Ixazomib | — | — | — | missing |
| Trametinib / Binimetinib | — | — | — | missing |
| Dabrafenib / Encorafenib | 0.38618 | 0.36137 | 0.02482 | correct |
| Capivasertib / Ipatasertib | 0.29571 | 0.23684 | 0.05887 | correct |
| AZD-8055 / Sapanisertib | — | — | — | missing |
| Pemigatinib / Futibatinib | — | — | — | missing |

### Exploratory comparisons

Agreement counts first choices preserved on rows with a unique choice in both analyses. Rank stability is the Spearman correlation of true ranks across common evaluable rows. The number of available drugs varies.

| Comparison | Scorable | Hits / 12 | Same first choice | Rank stability |
|---|---:|---:|---:|---:|
| cosine | 6 | 2 | 3 / 6 | 0.98518 |
| exclude contradictions | 4 | 0 | 4 / 4 | 1.00000 |
| exclude duplicates | 0 | 0 | 0 / 0 | — |
| jaccard | 6 | 1 | 0 / 5 | 0.08824 |
| omit source 0 | 6 | 0 | 6 / 6 | 1.00000 |
| omit source 1 | 7 | 1 | 6 / 6 | 1.00000 |
| omit source 2 | 7 | 1 | 4 / 6 | 0.97059 |
| pearson | 6 | 3 | 3 / 6 | 0.93934 |
| residual | 6 | 4 | 0 / 6 | 0.63013 |
| seed 101 | 6 | 0 | 6 / 6 | 1.00000 |
| seed 202 | 3 | 0 | 3 / 3 | 1.00000 |
| signed overlap | 6 | 0 | 0 / 5 | 0.86966 |
| source 0 | 8 | 1 | 6 / 6 | 1.00000 |
| source 0 seed 101 | 7 | 1 | 6 / 6 | 1.00000 |
| source 0 seed 202 | 5 | 0 | 4 / 4 | 1.00000 |
| source 1 | 7 | 0 | 6 / 6 | 0.98518 |
| source 1 seed 101 | 6 | 0 | 6 / 6 | 0.98518 |
| source 1 seed 202 | 7 | 0 | 6 / 6 | 0.98518 |
| source 2 | 7 | 1 | 6 / 6 | 1.00000 |
| source 2 seed 101 | 6 | 0 | 6 / 6 | 0.98561 |
| source 2 seed 202 | 5 | 1 | 4 / 4 | 1.00000 |

Two of the 36 usable individual draws ranked the correct drug first. Both were Binimetinib, from P0 with seed 101 and P2 with seed 202. Neither P1 draw qualified, which excluded the aggregate. None of the usable draws for the six scorable drugs ranked its own drug first. Averaging did not improve first-choice identification for those drugs. The draws are dependent observations.

| Draw characteristic | Correlation with same-drug similarity | Usable draws |
|---|---:|---:|
| contradictions | -0.32436 | 36 |
| duplicates | -0.33904 | 36 |
| seconds | -0.18970 | 36 |
| tokens | -0.19339 | 36 |

Correlations describe variation among usable draws. Length and duration can depend on the drug and the source. These associations do not estimate a causal effect of extending a draw.

## 12,000 tokens

| Predicted drug | Contributions | First | Second | Third | True rank | True ρ | Best competitor | Competitor ρ | Gap | Right class |
|---|---|---|---|---|---:|---:|---|---:|---:|---|
| Bortezomib | 0 / 0 / 0 | — | — | — | — | — | — | — | — | — |
| Ixazomib | 1 / 1 / 0 | — | — | — | — | — | — | — | — | — |
| Trametinib | 2 / 2 / 2 | Binimetinib | Trametinib | Dabrafenib | 2 | 0.43730 | Binimetinib | 0.44566 | 0.00836 | True |
| Binimetinib | 1 / 0 / 1 | — | — | — | — | — | — | — | — | — |
| Dabrafenib | 2 / 2 / 2 | Binimetinib | Dabrafenib | Trametinib | 2 | 0.37987 | Binimetinib | 0.38252 | 0.00265 | False |
| Encorafenib | 2 / 2 / 2 | Binimetinib | Dabrafenib | Trametinib | 11 | 0.00631 | Binimetinib | 0.35820 | 0.00328 | False |
| Capivasertib | 2 / 2 / 1 | Binimetinib | Dabrafenib | Trametinib | 6 | 0.22518 | Binimetinib | 0.35684 | 0.01090 | False |
| Ipatasertib | 2 / 2 / 1 | Binimetinib | Dabrafenib | Trametinib | 9 | 0.07462 | Binimetinib | 0.35777 | 0.02721 | False |
| AZD-8055 | 1 / 2 / 2 | Binimetinib | Dabrafenib | Trametinib | 9 | 0.10609 | Binimetinib | 0.37539 | 0.00638 | False |
| Sapanisertib | 0 / 0 / 0 | — | — | — | — | — | — | — | — | — |
| Pemigatinib | 0 / 0 / 0 | — | — | — | — | — | — | — | — | — |
| Futibatinib | 0 / 0 / 0 | — | — | — | — | — | — | — | — | — |

| Pair | Correct sum | Swapped sum | Margin | Result |
|---|---:|---:|---:|---|
| Bortezomib / Ixazomib | — | — | — | missing |
| Trametinib / Binimetinib | — | — | — | missing |
| Dabrafenib / Encorafenib | 0.38618 | 0.36137 | 0.02482 | correct |
| Capivasertib / Ipatasertib | 0.29980 | 0.22991 | 0.06989 | correct |
| AZD-8055 / Sapanisertib | — | — | — | missing |
| Pemigatinib / Futibatinib | — | — | — | missing |

### Exploratory comparisons

Agreement counts first choices preserved on rows with a unique choice in both analyses. Rank stability is the Spearman correlation of true ranks across common evaluable rows. The number of available drugs varies.

| Comparison | Scorable | Hits / 12 | Same first choice | Rank stability |
|---|---:|---:|---:|---:|
| cosine | 6 | 2 | 3 / 6 | 1.00000 |
| exclude contradictions | 4 | 0 | 4 / 4 | 1.00000 |
| exclude duplicates | 0 | 0 | 0 / 0 | — |
| jaccard | 6 | 1 | 0 / 5 | 0.04478 |
| omit source 0 | 6 | 0 | 6 / 6 | 0.98518 |
| omit source 1 | 7 | 1 | 6 / 6 | 1.00000 |
| omit source 2 | 7 | 1 | 4 / 6 | 0.98518 |
| pearson | 6 | 3 | 3 / 6 | 0.95346 |
| residual | 6 | 4 | 0 / 6 | 0.74620 |
| seed 101 | 6 | 0 | 6 / 6 | 0.98518 |
| seed 202 | 3 | 0 | 3 / 3 | 1.00000 |
| signed overlap | 6 | 0 | 0 / 5 | 0.79446 |
| source 0 | 8 | 1 | 6 / 6 | 1.00000 |
| source 0 seed 101 | 7 | 1 | 6 / 6 | 0.98518 |
| source 0 seed 202 | 6 | 0 | 5 / 5 | 1.00000 |
| source 1 | 7 | 0 | 6 / 6 | 1.00000 |
| source 1 seed 101 | 6 | 0 | 6 / 6 | 1.00000 |
| source 1 seed 202 | 7 | 0 | 6 / 6 | 1.00000 |
| source 2 | 7 | 1 | 6 / 6 | 0.98518 |
| source 2 seed 101 | 6 | 0 | 6 / 6 | 0.97101 |
| source 2 seed 202 | 5 | 1 | 4 / 4 | 1.00000 |

Two of the 37 usable individual draws ranked the correct drug first. Both were Binimetinib, from P0 with seed 101 and P2 with seed 202. Neither P1 draw qualified, which excluded the aggregate. None of the usable draws for the six scorable drugs ranked its own drug first. Averaging did not improve first-choice identification for those drugs. The draws are dependent observations.

| Draw characteristic | Correlation with same-drug similarity | Usable draws |
|---|---:|---:|
| contradictions | -0.34817 | 37 |
| duplicates | -0.35673 | 37 |
| seconds | -0.21954 | 37 |
| tokens | -0.22295 | 37 |

Correlations describe variation among usable draws. Length and duration can depend on the drug and the source. These associations do not estimate a causal effect of extending a draw.
