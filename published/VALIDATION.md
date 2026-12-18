# Validation of the December 2026 study

The original local workflow verified both independent pilot calls and all 72 panel records. All 51 tests passed with the original assets. Every panel call finished without an infrastructure retry. Thirty-five reached 12,000 tokens without a natural stop and remained excluded. One additional draw finished at 10,881 tokens. The protocol required at least one valid draw from each of three starting profiles to score a drug.

| Check | Outcome |
|---|---|
| Inputs | 12 compounds, 3 starting profiles and 2 seeds each. All inputs fit the full output budget. |
| Source data | 127,212 reference values reconciled across 10,601 common genes and 12 measured conditions. |
| Decoder | An independent reconstruction of 37 usable panel outputs and both pilots gave maximum absolute residual error of 3.41 × 10⁻⁷. |
| Masking | Both sets of anonymous scores and prediction hashes were sealed before the analysis read the key. Masking was computational. |
| Ranking | All 72 eligible correlations per cutoff matched an independent calculation to within 10⁻¹². Each cutoff had 72 missing cells from six unavailable rows. |
| Chance | The full permutation distribution accounted for 479,001,600 assignments. All 64 within-pair swaps were checked separately. |
| Cost | The workflow including pilots and initial exports took 4 h 44 min 05 s. Peak sampled process Metal driver allocation was 18.71 GiB. Sampling can miss transient peaks. An idle LM Studio model briefly shared system memory during the original run. It generated no study outputs. |

## Audit boundaries

The [public verification script](../scripts/check_published.py) checks score-level claims with the archived matrices. The [full local check](../scripts/independent_panel_check.py) requires original run files and contains expectations specific to this fixed study. Model downloads and measured expression values are excluded from this public archive. Some hashes therefore refer to files that can only be checked locally.

For the public package, we separated published results from new outputs, removed machine-specific installation paths, made the hardware check record the current Apple Silicon machine, and made data-dependent tests skip when the required assets are absent. The setup and validation commands passed with cached source assets and the pinned model. No new model predictions were generated during publication. The original paper and three results files are unchanged.

The four residual-only matches are exploratory. Sparse reference conditions, missing outputs, pooled plates, differences in expression normalization and uncertain training overlap limit interpretation. No prospective or clinical efficacy claims follow.
