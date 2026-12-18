# CellGemma input and decoder audit

This review covers the frozen inputs, the installed Transformers code and the computation between generated text and expression vectors. It does not certify the outcome of an inference run. For independent replication from the project directory after downloading the assets, run the following.

```sh
.venv/bin/python -m src.study prepare
.venv/bin/python -m scripts.verify_sources
.venv/bin/python -m pytest -q tests/test_cell.py tests/test_study.py
```

## Model and controls

The [Google checkpoint](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76) provides the Gemma 4 text configuration, tokenizer, controls, Tahoe mean shift and Tahoe decoder. The model input function reads the preamble as a string literal from the checksum-pinned model card. It never imports downloaded Python. The [Google example application](https://huggingface.co/spaces/google/cellgemma/blob/328fef021e6f56f780da3a6f27a67b7c7a2c3d1d/engine.py) independently confirms the same preamble, isomeric canonicalization with RDKit, turn format and decoder equations. The example application's generation cap and partial-output heuristics are unsuitable here. The study protocol defines both budgets and excludes truncated outputs from reconstruction.

The first three distinct entries under Tahoe in controls_sample.json carry the shared annotations A549 and CVCL_0023. Recomputing descending positive expression ranks with the pinned NumPy version reproduced each stored 1,000-gene source sentence exactly. Ties in source values are common. The script stops on a ranking discrepancy. It aligns the mean shift by symbol to all 19,720 uppercased, unique control genes. No further normalization is applied to Google's already processed values. Their nonzero gene counts differ from the original observations linked by barcode. The model card describes pseudobulking, library-size normalization and log1p preprocessing. The linked observations establish control identity but do not establish which cells contributed to each processed vector or whether any specific cells entered training.

The audit checks the three IDs globally in [Tahoe observation metadata](https://huggingface.co/datasets/tahoebio/Tahoe-100M/blob/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8/metadata/obs_metadata.parquet). Their records identify DMSO vehicle samples on plate12. Two IDs share a sample and two share a sublibrary. These profiles represent computational starting conditions. They should not be counted as independent biological replicates. The treatment conditions share plate2. A mismatch in source and treatment batches and possible overlap with the pooled control reference complicate interpretation.

## Prompt and runtime review

The audit compares each stored request, token sequence and chemical InChIKey against a separately assembled prompt, verifies the randomized schedule and checks seed pairing. Only the compound name, canonicalized deposited structure, dose and the two ranked gene lists enter the fixed template. A canonicalized structure preserves unspecified stereochemistry. Agreement here establishes continuity with the deposited representation, not complete stereochemical identification.

All 72 planned primary requests fit the full output allowance. The input ranges from 4,130 to 4,156 tokens. Both pilot requests use 4,143 input tokens. Although the model config declares 131,072 positions, this study enforces 16,384. The longest primary request can occupy 16,156 positions. The separate 8,192-token prefix remains an analytical observation within the same draw.

The installed Transformers release resolves the per-request GenerationConfig over the model's defaults. The audit found the older use_model_defaults keyword was unsupported and the runtime now omits it. The configuration test invokes the installed generation and length-resolution methods without any forward pass. It checks natural stop IDs 1 and 106, the absence of a forced stop, unconstrained minimum generation length and the requested sampling controls. On Metal the library may defer stop checks and streamer callbacks by one step after the first token. The 8,192 time records when the observer receives that prefix. Throughput includes sampling, synchronization and checkpoint overhead. Memory summaries are sampled high-water observations and can miss transient peaks between samples.

## Reconstruction and tests

The Tahoe mean-shift baseline is the elementwise nonnegative part of source plus mean shift. Signed entries are split on whitespace and uppercased. Unsigned or malformed entries and unknown genes are retained in diagnostics and excluded from decoder inputs. Duplicate counts are repeated occurrences beyond the first of a given valid signed symbol. Conflict counts are the number of distinct valid genes emitted with both signs. A conflict excludes the entire gene from the decoder input, even if one sign is more frequent. Remaining entries keep first-occurrence order within direction. The caller must provide a natural end marker and at least one entry must survive cleaning.

The CPU float32 decoder uses direction, zero-based direction rank, both cleaned list lengths and the last of eight task indicators. It also receives that gene's mean-shift baseline. Genes absent from the valid list retain the baseline. This convention applies only to reconstructed model vectors. Missing measurements are never assigned a zero response. The residual is added to the baseline before subtracting the original source for scoring. Residual signs alone do not describe the change from source.

Tests compare the decoder against a separate NumPy calculation with the original weights, detect invalid shapes and nonfinite values, and exercise duplicate, conflict and empty-list handling. Test-only inputs are isolated from the study. The runtime compares the streamed IDs with the returned generation, checks the 8,192 prefix when reached, and keeps raw generations separate from CPU decoding and statistical analysis. The saved source audit and run ledger support verification of actual results when available.

## Post-run reconstruction check

Once both pilot records and the full job ledger exist, run `.venv/bin/python -m scripts.check_reconstruction`. The checker reads the recorded IDs, verifies raw checksums, rebuilds signed lists with a second parser and checks each eligible vector using the original weights and a separate NumPy calculation. It compares all genes with relative tolerance 0.00002 and absolute tolerance 0.000003 to allow for float32 rounding. It checks the float32 reconstruction identities exactly. Results are saved to `reproducibility/reconstruction.json`. Any failure requires review before publication.
