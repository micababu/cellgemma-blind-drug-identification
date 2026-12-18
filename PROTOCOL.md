# The blind drug identification challenge

Michał Babula  /  MOSAIC  /  Independent exploratory computational study

### Prespecified protocol

This document describes the planned analysis and records verified inputs. It contains no prediction results.

### Primary question

Can Google CellGemma match a given drug to its measured A549 transcriptional response among twelve masked candidates?

### Study design

We compare six pairs of pharmaceutical compounds. Each compound has three starting profiles and two matched sampling seeds. The primary endpoint counts unique correct top choices among all twelve drugs at a cutoff of 8,192 generated tokens.

### Sensitivity analysis

The same generation may continue to 12,000 tokens. We measure the number of additional usable predictions, the change in identification counts and the extra time. We retain incomplete trajectories for technical review.

### Scope

This test uses existing laboratory measurements. It cannot resolve training overlap or establish prospective or clinical utility.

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
