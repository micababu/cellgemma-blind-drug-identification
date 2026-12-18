# Computational biology review

The benchmark uses A549, a human lung cancer cell line identified as [CVCL_0023](https://www.cellosaurus.org/CVCL_0023). This is a fixed-panel, retrospective test. The matching algorithm compares two summaries of a transcriptional response in the same underlying screen. It does not infer a treatment recommendation.

## Acquisition and dose

Run `.venv/bin/python -m src.metadata_prep` from the study root, followed by `.venv/bin/python -m src.measured`. The first stage projects only condition metadata and cell counts from the Arc table. It records the selection before the second stage can access treatment effects. Filtered single-cell counts are used to verify pooling. No raw single-cell expression matrices are downloaded.

* [Tahoe-100M](https://huggingface.co/datasets/tahoebio/Tahoe-100M/tree/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8/metadata) provides treatment, cell-line and per-cell metadata under CC0-1.0. See [Zhang et al., Cell (2026)](https://doi.org/10.1016/j.cell.2026.08.035).
* [Arc PIE Tahoe-100M](https://huggingface.co/datasets/arcinstitute/PIE_tahoe100m/blob/0d5089a2b4f13239383f135ef8e2db2462a00808/README.md) provides differential expression within cell line, grouped by drug and dose against DMSO vehicle. The pinned revision omits a dataset license. Keep source and derived numerical datasets local. Clarify rights before external distribution of data or data-bearing reports.
* [The selection rule](../metadata/eligibility.md) was recorded before extracting any effects. All 12 drugs occurred at 0.05, 0.5 and 5 µM, with common plates 1, 2 and 3. Thus 0.5 µM was selected. A single treatment plate per drug was impossible at every shared dose. The exact Trametinib and Binimetinib names also occurred on plates 10, 11 and 12, respectively by dose. This is a source of confounding correlated with MEK group membership. The processed reference cannot isolate the common plate.
* [Panel metadata](../metadata/panel.json) includes the deposited SMILES, CID, drug name, as-reported target annotations, reviewed mechanism and source. [All conditions](../metadata/conditions.json) and [sample counts](../metadata/sample_counts.json) permit review of every plate and dose. In panel metadata, `plate` is the plate shared by the panel and `plates` lists all contributors.

| Drug | Group | Plate 2 cells | Plate 11 cells | Total treated | Independent mechanism source |
|---|---|---:|---:|---:|---|
| Bortezomib | Proteasome | 2,288 | — | 2,288 | [NCI](https://www.cancer.gov/publications/dictionaries/cancer-drug/def/bortezomib) |
| Ixazomib | Proteasome | 3,536 | — | 3,536 | [ChEBI](https://www.ebi.ac.uk/chebi/searchId.do?chebiId=CHEBI:90942) |
| Trametinib | MEK | 2,053 | 1,997 | 4,050 | [NCI, active moiety](https://www.cancer.gov/publications/dictionaries/cancer-drug/def/trametinib-dimethyl-sulfoxide) |
| Binimetinib | MEK | 2,285 | 2,639 | 4,924 | [NCI](https://www.cancer.gov/publications/dictionaries/cancer-drug/def/binimetinib) |
| Dabrafenib | BRAF | 1,976 | — | 1,976 | [NCI](https://www.cancer.gov/publications/dictionaries/cancer-drug/def/dabrafenib) |
| Encorafenib | BRAF | 1 | — | 1 | [NCI](https://www.cancer.gov/publications/dictionaries/cancer-terms/def/encorafenib) |
| Capivasertib | AKT | 3,317 | — | 3,317 | [NCI](https://www.cancer.gov/publications/dictionaries/cancer-drug/def/capivasertib) |
| Ipatasertib | AKT | 1,139 | — | 1,139 | [NCI](https://www.cancer.gov/publications/dictionaries/cancer-drug/def/ipatasertib) |
| AZD-8055 | mTOR | 2,848 | — | 2,848 | [ChEBI](https://www.ebi.ac.uk/chebi/searchId.do?chebiId=CHEBI:91329) |
| Sapanisertib | mTOR | 1,782 | — | 1,782 | [NCI](https://www.cancer.gov/publications/dictionaries/cancer-drug/def/sapanisertib) |
| Pemigatinib | FGFR | 38 | — | 38 | [NCI](https://www.cancer.gov/publications/dictionaries/cancer-drug/def/pemigatinib) |
| Futibatinib | FGFR | 3,161 | — | 3,161 | [NCI](https://www.cancer.gov/publications/dictionaries/cancer-drug/def/futibatinib) |

Each condition shares a reference of 60,135 A549 DMSO cells. These are shared observations. Treatment counts also represent individual cells, with no inference about the number of independent biological replicates. The Encorafenib reference comes from **one treated cell** and cannot resolve cell-to-cell variability. Pemigatinib has just 38 cells. The protocol specified no threshold beyond presence. Retaining them protects the dose and panel decision but seriously limits interpretation of ranks for the BRAF and FGFR pairs and the full comparison. Sparse or noisy distractors can affect every row. The count differences alone cannot establish toxicity or causal drug effects.

## Chemistry and identity

PubChem PUG REST lookups by exact name agreed with all 12 deposited numeric CIDs. For each drug, RDKit confirmed the same molecular connectivity between the deposited representation and PubChem, checked by the first InChIKey block and canonical non-isomeric SMILES. Five matched the complete key. Seven Tahoe SMILES omit stereochemistry present in the PubChem record. The study keeps the deposited representations, including this uncertainty. Neither the reagents nor their stereochemical purity can be independently assayed from metadata.

The exact [Ixazomib record](https://pubchem.ncbi.nlm.nih.gov/compound/25183872) represents the active boronic acid. The [citrate prodrug](https://pubchem.ncbi.nlm.nih.gov/compound/56844015) and the separate Trametinib DMSO solvate label were excluded by exact name. The NCI solvate entry supports trametinib's pharmacological target only. The six target families simplify distinct selectivity profiles. For example, NCI highlights FGFR1–3 for Pemigatinib, whereas the deposited annotations also list FGFR4. No inference depends on the accuracy of secondary target annotations.

The first eligible nonpanel label was 4EGI-1, with 3,537 treated cells on plate 2. PubChem's [name-based record](https://pubchem.ncbi.nlm.nih.gov/compound/6911989) differs in double-bond geometry from [Tahoe's CID](https://pubchem.ncbi.nlm.nih.gov/compound/5717952). The deposited structure leaves the geometry unspecified. Both agree on connectivity. The pilot retains the deposited representation, with no stereochemical substitution. It is excluded from all panel analyses.

## Biological interpretation of the model and reference

The [official checkpoint instructions](https://huggingface.co/google/cellgemma-e4b/blob/6212145e0131d3744171739ea5232afc6aaa7c76/README.md) describe library normalization and log1p-transformed protein-coding profiles. The three bundled profiles are computational starting points. Their nonzero gene counts are 7,723, 7,574 and 7,504. On inverse log1p transformation each sums to approximately 1,543. They should not be equated to raw individual-cell count vectors even though their identifiers link to observations. Use their expression fields as supplied without rescaling.

I compared the study code in `src/cell.py` against the checkpoint and [Google's demo](https://huggingface.co/spaces/google/cellgemma/blob/328fef021e6f56f780da3a6f27a67b7c7a2c3d1d/engine.py). Both rank the top 1,000 positive genes for source and baseline. The official baseline applies the global Tahoe shift and clamps at zero. The decoder uses zero-based ranks separately by sign, effective up/down list sizes, the last of eight task indicators and the per-gene baseline. The study removes conflicting signs and repeated entries before recalculating those features, as prespecified. Its validity pattern accepts all 19,720 symbols in the supplied vocabulary. Residual signs indicate deviations from the model baseline. The total comparison vector subtracts source from reconstructed expression.

Arc's reference uses gpudge 0.7.0 on counts, CP10k normalization and a 5 CPM inclusion threshold. The reference effect is the supplied log2 fold change of treated versus DMSO, without recomputation. Restrict exact uppercase symbols to those unambiguous in every condition and the decoder. No aliases, zero filling, p-value thresholds or effect-based selection are used. Spearman correlation compares ranks across genes and does not resolve differences in normalization, cell composition or measurement noise. This differs from Google's Pearson delta benchmark.

The [model card](https://huggingface.co/google/cellgemma-e4b) documents Tahoe in model development and multiple held-out benchmark categories. The pinned artifact has no official per-condition split manifest. [Discussion 1](https://huggingface.co/google/cellgemma-e4b/discussions/1) includes a third-party split reconstruction, which cannot establish exclusion from training. Thus the panel may overlap training, validation or test data. Matching is retrospective. It cannot establish generalization to novel compounds, clinical effects or prospective drug discovery.

## Verification outcomes

The [count reconciliation](../metadata/sample_counts.json) reproduced all 36 panel treatment totals across the three doses using A549 rows marked `full`. The middle dose covers 29,060 treated observations. The 60,135 controls equal the sum of all 14 plates, including 7,080 on plate 2, 4,846 on plate 11 and 4,023 on plate 12. This exact agreement supports pooling, although the PIE table alone cannot prove membership of specific cells.

The [source audit](source_audit.json) links the three source identifiers to plate 12 DMSO samples smp_2645 and smp_2646. Their raw gene counts are 918, 1,451 and 1,133. These counts differ substantially from the bundled expression profiles. The exact cell membership of the source aggregates is unresolved. The source identifiers fall within the inferred control pool, so independence of the reference controls and computational starting profiles cannot be assumed.

[Gene mapping](../metadata/gene_mapping.json) found 10,638 shared measured symbols. Of those, 10,601 were also in the decoder. There were no duplicate uppercase symbols within the selected conditions. A separate PyArrow read and pandas pivot reproduced the 127,212 retained log2 fold changes as an unordered collection of complete gene-aligned profiles, without consulting the answer key. Run `.venv/bin/python -m scripts.verify_reference` to reproduce the [independent audit](reference_audit.json). Re-execution of metadata preparation and masking yielded an identical measured file and preserved the original decision lock.
