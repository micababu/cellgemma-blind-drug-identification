# Can a predicted signature identify the drug?

Michał Babula  /  MOSAIC  /  Independent exploratory computational study

### Abstract

In a retrospective A549 benchmark, CellGemma predictions led to 0 correct drug identities out of 12 at the primary cutoff. Random reassignment gave an expectation of 0.50 (exact upper-tail p = 1). A drug-independent baseline matched 1. Of 72 planned outputs, 36 qualified at 8,192 tokens and 37 at 12,000. Allowing 12,000 tokens did not change the correct identification count (0 at the primary cutoff, 0 with extension).

Six drugs lacked a usable prediction from at least one starting profile. All six scorable drugs selected Binimetinib at both the 8,192- and 12,000-token cutoffs.

The strongest match belonged to the correct class for 1 of 12 drugs. In a separate comparison, 2 of six pairs favored the correct assignment. Only 2 pairs could be scored.

### Introduction

A drug effect may resemble a generic response to chemical treatment. Recovering a compound’s identity requires discriminating its signature from alternatives, including a drug that shares its target family. We asked whether the predicted pattern contains enough information for this narrower task.

We compared model-generated changes with experimentally measured changes from a single cell line. The matching software ranked responses. The model had no access to the anonymous measurements during generation.

### Interpretation

The test describes this fixed panel. Possible training overlap and sparse reference measurements limit inference about other compounds, model generalization or therapeutic effects.

## Twelve compounds in one cell line

The question is whether a drug-specific prediction can distinguish one measured transcriptional response from eleven competing responses. A second question is whether it can distinguish two inhibitors of the same target family. A third concerns the cost of allowing longer outputs [1,2].

We selected A549 (CVCL_0023) and froze eligibility from metadata before reading effects [3–5]. All drugs had measurements at 0.05, 0.5 and 5 µM. The prespecified middle dose gave a common plate 2. PIE pools additional plate 11 observations for both MEK inhibitors. DMSO controls total 60,135 across 14 plates.

| Compound | Class | PubChem CID | Plate | Treated cells |
|---|---|---|---|---|
| Bortezomib | Proteasome | 387447 | 2 | 2288 |
| Ixazomib | Proteasome | 25183872 | 2 | 3536 |
| Trametinib | MEK | 11707110 | 2, 11 | 4050 |
| Binimetinib | MEK | 10288191 | 2, 11 | 4924 |
| Dabrafenib | BRAF | 44462760 | 2 | 1976 |
| Encorafenib | BRAF | 50922675 | 2 | 1 |
| Capivasertib | AKT | 25227436 | 2 | 3317 |
| Ipatasertib | AKT | 24788740 | 2 | 1139 |
| AZD-8055 | mTOR kinase | 25262965 | 2 | 2848 |
| Sapanisertib | mTOR kinase | 45375953 | 2 | 1782 |
| Pemigatinib | FGFR | 86705695 | 2 | 38 |
| Futibatinib | FGFR | 71621331 | 2 | 3161 |

PubChem identity checks confirmed the deposited connectivity for all compounds [11]. Seven structures leave stereochemistry unspecified. RDKit canonicalization preserved these uncertainties. We used the active ixazomib record. A pharmacological pair is a design stratum and implies no equivalence in potency or selectivity.

Encorafenib has only one treated cell. Its measured profile offers no estimate of cell-to-cell variation. Pemigatinib has 38 cells. We retained both and made no selection by effect strength. A noisy competitor can alter every ranking.

## From an input profile to a drug signature

Google’s CellGemma E4B runs locally in BF16 with eager attention on an Apple M5 Max, 40 GPU cores and 64 GiB unified memory. The study runtime uses macOS 27.2, Python 3.12.16, PyTorch 2.16.0 and Transformers 5.27.1. The official text model has 42 layers. Its separate Tahoe decoder runs in CPU float32 [1,2].

The first three distinct bundled A549 profiles link to plate 12 DMSO records. They are processed model inputs. Two share a sample. We kept Google’s normalized log1p expression values. The shared baseline clips source plus the Tahoe global shift at zero. Each prompt included the drug name, deposited structure, dose and top 1,000 positive genes for source and baseline, without class labels [6,7].

Each drug used the same three profiles and two matched seeds (101 and 202). A seeded shuffle (20261218) ordered 72 serial draws. Two separate 4EGI-1 pilot calls use profile 0 and seed 42. The pilot retained the deposited unspecified geometry because the PubChem name lookup and Tahoe CID disagree on the isomer.

Sampling uses temperature 0.7, top-k 64, top-p 0.95, one beam and KV caching. Every input fit the 16,384-token study context with a 12,000-token allowance. The 8,192 checkpoint does not interrupt a continuing draw. An EOS or end-of-turn token at either exact boundary counts as natural completion. There is no forced stop token [8].

After excluding incomplete generations, we removed malformed entries, unknown symbols and genes with conflicting signs. We kept the first occurrence of each remaining signed gene. A valid list needs at least one entry. The decoder uses recomputed within-sign ranks, sign counts, task indicator and baseline expression. We check finite vectors and subtract source from baseline plus residual to obtain predicted total change.

We average eligible seeds within each source, then weight sources equally. A missing source makes the drug unscorable. The drug is the unit of analysis. Source profiles and sampling seeds do not supply independent biological replicates.

## Matching and statistical inference

We used the A549 differential expression file from Arc Institute PIE, which reports treated-versus-DMSO log₂ fold change after CP10k normalization and a 5 CPM inclusion threshold [5,12]. The exact uppercase symbol intersection across all twelve conditions and the 19,720-gene decoder vocabulary yielded 10,601 unambiguous genes. We applied no additional significance or effect-size threshold and did not fill missing measurements.

A seeded shuffle (20261219) assigned opaque signature IDs. The model never received treatment responses or the answer key. Scoring used all twelve candidates for every eligible prediction. The analysis hashes prediction files and anonymous scores before reading the identity map. Computational masking does not prevent an analyst with filesystem access from reconstructing the answer key.

For each predicted change, we compute float64 Spearman correlations using average ranks. A unique maximum gives one independent call. A tie within 10⁻¹² gives no call. Missing predictions count as unmatched. The primary endpoint is correct first choices out of all twelve at 8,192 tokens. Top-three counts require the worst tied rank to be at most three. Median rank uses available midranks. Missing predictions contribute zero to mean reciprocal rank.

The exact upper-tail test fixes the calls and reassigns the twelve measured labels. Bitmask dynamic programming counts all 479,001,600 assignments. Inclusion–exclusion checks the result independently. Expected hits equal the number of unique first choices divided by twelve, counting rows separately even when their choices coincide. A second null enumerates the 64 label assignments within pairs.

These tests assume exchangeability under their respective null hypotheses. Shared target classes, unequal cell counts and pooled plates limit that interpretation. The panel was fixed in advance and cannot represent a random sample of drugs. Secondary analyses are exploratory, without multiplicity adjustment.

Our shared baseline uses the average of baseline minus source over all three profiles for every drug. Identical predictions cannot discriminate among compounds. Differences in normalization make the predicted and measured magnitudes incomparable. This rank-based endpoint differs from Google’s Pearson delta evaluations [1,9].

## Independent first choices

The primary analysis yielded 6 unscorable rows and 0 ambiguous calls. The correct drug fell within the top three for 2/12. Median available rank was 7.5 and mean reciprocal rank was 0.122.

| Prediction | First choice | True rank | True ρ | Top gap |
|---|---|---|---|---|
| Bortezomib | unscorable | — | — | — |
| Ixazomib | unscorable | — | — | — |
| Trametinib | Binimetinib | 2.0 | 0.43730 | 0.00836 |
| Binimetinib | unscorable | — | — | — |
| Dabrafenib | Binimetinib | 2.0 | 0.37987 | 0.00265 |
| Encorafenib | Binimetinib | 11.0 | 0.00631 | 0.00328 |
| Capivasertib | Binimetinib | 6.0 | 0.22518 | 0.01090 |
| Ipatasertib | Binimetinib | 10.0 | 0.07053 | 0.02519 |
| AZD-8055 | Binimetinib | 9.0 | 0.10609 | 0.00638 |
| Sapanisertib | unscorable | — | — | — |
| Pemigatinib | unscorable | — | — | — |
| Futibatinib | unscorable | — | — | — |

The gap is the strongest minus second-strongest correlation. Dashes indicate missing values. A candidate can win more than one row.

The observed count differed from its conditional random expectation by -0.500. The shared baseline chose Binimetinib for all twelve drugs. Its only hit came from Binimetinib’s own row, which CellGemma could not score. Both methods scored 0/6 on the same six rows.

Among the 6 calls, 1 selected the wrong drug within the correct class and 5 selected a different class. The exact test restricted to within-pair swaps yielded p = 1 for the first-choice count.

## Pair discrimination and cost of extension

The margin equals the sum of correctly paired correlations minus the sum after swapping the two labels. This assignment comparison can favor the correct pairing even when neither drug ranks first overall.

| Pair | Correct sum | Swapped sum | Margin | Outcome |
|---|---|---|---|---|
| Bortezomib / Ixazomib | — | — | — | missing |
| Trametinib / Binimetinib | — | — | — | missing |
| Dabrafenib / Encorafenib | 0.38618 | 0.36137 | 0.02482 | correct |
| Capivasertib / Ipatasertib | 0.29571 | 0.23684 | 0.05887 | correct |
| AZD-8055 / Sapanisertib | — | — | — | missing |
| Pemigatinib / Futibatinib | — | — | — | missing |

| Cutoff | Natural | QC pass | Hits | Class hits | Pairs favored |
|---|---|---|---|---|---|
| 8192 | 36 | 36 | 0 | 1 | 2 |
| 12000 | 37 | 37 | 0 | 1 | 2 |

Of 36 continuing draws, 1 ended naturally after the primary checkpoint. The number of late completions failing quality checks was 0. The extra 135,969 tokens took 4686.9 seconds. The recovery rate was 2.78% at 78.12 minutes per recovery.

Allowing 12,000 tokens did not change the correct identification count (0 at the primary cutoff, 0 with extension). These are nested prefixes of a single sampled trajectory per job. Timing reflects the observer callback and may lag a generated token on Metal.

Among natural completions, 36/36 and 37/37 had repeated signed genes. Conflicts occurred in 6/36 and 7/37, respectively.

## Technical performance and sensitivity

The two 4EGI-1 pilots produced 1,509 and 1,509 tokens. Their sequences were identical on replay. The panel generation window spanned 4.69 hours. Median throughput including prompt processing was 31.55 tokens/s across 72 recorded outputs. The highest sampled Metal driver allocation was 18.71 GiB. Sampling can miss transient peaks.

At the primary cutoff, generation required 2030.2 seconds per scorable compound. Cost per hit is undefined when no drugs match. The table shows exploratory comparisons on the fixed panel.

| Analysis | Hits at 8,192 | Unscorable | Hits at 12,000 | Unscorable |
|---|---|---|---|---|
| Pearson | 3 | 6 | 3 | 6 |
| Cosine | 2 | 6 | 2 | 6 |
| Signed overlap | 0 | 6 | 0 | 6 |
| Jaccard | 1 | 6 | 1 | 6 |
| Residual | 4 | 6 | 4 | 6 |
| Exclude contradictions | 0 | 8 | 0 | 8 |
| Exclude duplicates | 0 | 12 | 0 | 12 |
| Seed 101 | 0 | 6 | 0 | 6 |
| Seed 202 | 0 | 9 | 0 | 9 |
| Omit source 0 | 0 | 6 | 0 | 6 |
| Omit source 1 | 1 | 5 | 1 | 5 |
| Omit source 2 | 1 | 5 | 1 | 5 |

Signed overlap and Jaccard use the 100 largest absolute changes with their directions. Strict exclusions remove entire affected draws. Source omissions assess dependence on a starting profile. Changes in coverage can change the number of hits even when no shared ranking improves.

A complete one-to-one assignment was impossible because 6 predictions were missing.

## Discussion and conclusions

### What the rankings reveal

Six drugs lacked a usable prediction from at least one starting profile. All six scorable drugs selected Binimetinib at both the 8,192- and 12,000-token cutoffs. Trametinib was the only correct class call. Its measured profile ranked second, just behind the other MEK inhibitor. Independent scoring allows repeated winners.

At 12,000 tokens, 2/12 true identities ranked in the top three. Median rank was 7.5 and mean reciprocal rank was 0.1233, compared with 0.1224 initially. There were 6 unscorable drugs, 0 ties, 1 same-class error and 5 different-class errors. The extra Ipatasertib run improved its rank from tenth to ninth. The AKT margin rose from +0.05887 to +0.06989. The BRAF margin relies on a single treated Encorafenib cell.

At both cutoffs, exactly 239,500,800 label assignments yielded zero hits and the same number yielded one. The 64 within-pair swaps also split evenly, 32 each. No assignment could give more than one hit because all six calls chose the same candidate. Zero hits occurred in half of all assignments.

### Exploratory results

Using the decoded residual alone yielded 4/12 hits at both cutoffs for Trametinib, Dabrafenib, Capivasertib and Ipatasertib. This comparison relates deviations from the shared baseline to measured total changes. The shared shift may obscure differences between drugs. This hypothesis needs an independent test.

Across 36 eligible primary draws, same-drug similarity had Spearman correlations of -0.193 with length and -0.190 with duration. These repeated draws are dependent. Using each source alone gave 1, 0, 1 hits out of twelve in source order. The set of eligible compounds varied.

### Conclusion

In this retrospective A549 panel, total-change rankings showed no advantage over the shared baseline on comparable rows. Longer generation added computation without resolving a single new drug identity.

## Scope and reproducibility

The study is retrospective. CellGemma used Tahoe during development. The public split descriptions do not establish whether these compounds, A549 contexts or dose combinations were withheld [1,9,10]. Community reconstructions cannot establish exclusion. Masking the response labels at scoring time cannot remove training overlap.

The source profiles come from a different plate than the common treatment plate, and their linked controls may contribute to the pooled reference. The shared background signal, stereochemical uncertainty and sparse treatment conditions complicate attribution. Neither a favorable nor an unfavorable match establishes clinical efficacy, mechanism or prospective discovery.

To reproduce the study in a clean checkout, use ./experiment setup, ./experiment validate and ./experiment run. Monitor with ./experiment status and restart interrupted work with ./experiment resume. Recreate downstream calculations with ./experiment decode, ./experiment analyze and ./experiment report. Run ./experiment verify to check the outputs.

The project records dependency versions in uv.lock, hardware in environment/hardware.txt and input hashes in metadata/decision.json and manifests/experiment.json. The reference hash audit is in reproducibility/reference_audit.json. The statistical pipeline checks every available correlation separately with SciPy.

Model revision 6212145e0131d3744171739ea5232afc6aaa7c76. Tahoe revision 349e2a55f5538a3e73b32a06c6bdd8e9e87011e8. PIE revision 0d5089a2b4f13239383f135ef8e2db2462a00808. The separate LM Studio GGUF installation is excluded from all study calculations.

Sources for numerical checks include metadata/panel.json, metadata/gene_mapping.json, pilot/summary.json, predictions/index.json, results/primary_8192.json, results/extended_12000.json and results/comparison.json. Replaying a saved output is distinct from reproducing a stochastic trajectory on different hardware or software.

## References

1. [CellGemma Team. Predicting transcriptional responses to diverse perturbations with CellGemma. Google DeepMind, 2026. Table M.4 and methods M.2.](https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf)

2. [Google. CellGemma E4B checkpoint, tokenizer, Tahoe controls and expression decoder.](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76)

3. [Zhang J, et al. Tahoe-100M. Mapping drug-induced molecular phenotypes at single-cell resolution. Cell. 2026.](https://doi.org/10.1016/j.cell.2026.08.035)

4. [Tahoe Bio. Tahoe-100M experimental metadata.](https://huggingface.co/datasets/tahoebio/Tahoe-100M/tree/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8/metadata)

5. [Arc Institute. PIE Tahoe-100M, A549 differential expression.](https://doi.org/10.57967/hf/11209)

6. [Google. CellGemma prediction templates and generation guidance.](https://gemma.ai/models/cellgemma/inference/)

7. [Google. Two-stage CellGemma example implementation.](https://huggingface.co/spaces/google/cellgemma/blob/328fef021e6f56f780da3a6f27a67b7c7a2c3d1d/engine.py)

8. [Hugging Face. GenerationConfig and generation methods.](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)

9. [Google. CellGemma model card.](https://gemma.ai/models/cellgemma/model-card/)

10. [CellGemma community. Discussion of held-out IDs and missing split definitions.](https://huggingface.co/google/cellgemma-e4b/discussions/1)

11. [NCBI. PubChem. Compound records are identified by CID in the cohort table.](https://pubchem.ncbi.nlm.nih.gov/)

12. [Arc Institute. PIE reference file schema and processing methods.](https://huggingface.co/datasets/arcinstitute/PIE_tahoe100m/blob/0d5089a2b4f13239383f135ef8e2db2462a00808/README.md)
