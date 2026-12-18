# Data and model downloads

[Study home](README.md) · [Archived files and SHA-256 digests](published/evidence/files.json) · [All upstream URLs, byte sizes and SHA-256 digests](published/downloads.json)

The study used 12 drugs in A549 cells at 0.5 µM. These downloads cover the study inputs and both pilot calls. The complete Tahoe-100M collection across other cell lines was outside the experiment.

## Original study data on GitHub

| Archive | Contents |
|---|---|
| [Model outputs and prompts](published/evidence/generations.tar.xz) | 72 raw generations, 1,003 intermediate checkpoints, 74 prompts, and separate pilot files |
| [Predictions and scoring](published/evidence/predictions.tar.xz) | Job records, exclusions, decoded vectors, shared baseline, anonymous score matrices, aggregates, mapping key and reconstruction checks |
| [Decoder weights and inputs](published/evidence/inputs.tar.xz) | Official Tahoe expression decoder weights and mean shift, model configuration and card, three small Tahoe metadata tables, compound lookups and Apache 2.0 text |
| [Results](published/results/) | Both token limits, all scores and rankings, exploratory comparisons and costs |

The archives contain study data only. Model outputs are predictions. The laboratory measurements used for scoring come from Arc Institute PIE.

## Replay the original predictions

From a clean clone with Python 3.12 and uv, run the following commands. They do not start a new language model or resample any prediction.

```sh
uv sync --frozen --python 3.12
.venv/bin/python scripts/restore.py replay
```

This extracts the evidence into `replication/`, fetches the A549 reference, tokenizer and controls from their pinned sources (about 589 MB combined), reconstructs measured profiles and decoded predictions, checks the original statistical hashes and rebuilds the scientific figures. Reproduction of exact floating-point results can depend on the platform. For a score-only check without any downloads use `python3 scripts/check_published.py`.

## Get the full study inputs and weights

The download tool accepts one mode per invocation. Use `--dest DIRECTORY` to change the destination, or `--cache DIRECTORY` to link already verified assets from a previous study directory. Existing files are checked against SHA-256 digests. The optional GGUF was tested in LM Studio separately and did not generate the study outputs.

| Mode | Command | What it retrieves |
|---|---|---|
| Local evidence | `python3 scripts/restore.py archive` | All three archives, unpacked and checked |
| Datasets | `python3 scripts/restore.py data` | Evidence plus the original study data files, including the 2.29 GB observation metadata and 483 MB A549 reference |
| Study weights | `python3 scripts/restore.py model` | The 13 files used from Google CellGemma E4B, including all three BF16 shards and the decoder, about 15.57 GB |
| Optional LM Studio weights | `python3 scripts/restore.py gguf` | The 15.48 GB community BF16 GGUF |
| All files and replay | `.venv/bin/python scripts/restore.py all` | All groups, about 33.82 GB of upstream assets, followed by the statistical replay |

## Original hosts and usage terms

Google publishes [CellGemma E4B](https://huggingface.co/google/cellgemma-e4b) under Apache 2.0. See the [license text](THIRD_PARTY_APACHE_2.txt) and the original model card in the inputs archive. The optional [GGUF conversion](https://huggingface.co/galinilin/cellgemma-e4b-GGUF) is a separate artifact. [Tahoe-100M](https://huggingface.co/datasets/tahoebio/Tahoe-100M) lists CC0. The [PIE dataset card](https://huggingface.co/datasets/arcinstitute/PIE_tahoe100m) did not specify redistribution terms when checked. The replay retrieves that source file directly and builds the exact measured subset locally.

Large files remain on their public upstream hosts. [GitHub blocks regular Git files above 100 MiB](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github). The largest study shard and optional GGUF exceed even the [largest per-file Git LFS tier](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage).

## Direct, version-pinned links

The table includes small files already present in the archives so each upstream object can also be retrieved separately. For the PubChem response snapshots use the inputs archive and [original query URLs](published/metadata/dataset_files.json).

| Group | File | Bytes |
|---|---|---:|
| model | [data/model/README.md](https://huggingface.co/google/cellgemma-e4b/resolve/6212145e0131d3744171739ea5232afc6aaa7c76/README.md) | 28,148 |
| model | [data/model/config.json](https://huggingface.co/google/cellgemma-e4b/resolve/6212145e0131d3744171739ea5232afc6aaa7c76/config.json) | 2,754 |
| model | [data/model/controls_sample.json](https://huggingface.co/google/cellgemma-e4b/resolve/6212145e0131d3744171739ea5232afc6aaa7c76/controls_sample.json) | 65,185,883 |
| model | [data/model/decoders/tahoe/config.json](https://huggingface.co/google/cellgemma-e4b/resolve/6212145e0131d3744171739ea5232afc6aaa7c76/decoders/tahoe/config.json) | 68 |
| model | [data/model/decoders/tahoe/mean_delta_global.json](https://huggingface.co/google/cellgemma-e4b/resolve/6212145e0131d3744171739ea5232afc6aaa7c76/decoders/tahoe/mean_delta_global.json) | 680,602 |
| model | [data/model/decoders/tahoe/model.safetensors](https://huggingface.co/google/cellgemma-e4b/resolve/6212145e0131d3744171739ea5232afc6aaa7c76/decoders/tahoe/model.safetensors) | 12,100 |
| model | [data/model/generation_config.json](https://huggingface.co/google/cellgemma-e4b/resolve/6212145e0131d3744171739ea5232afc6aaa7c76/generation_config.json) | 182 |
| model | [data/model/model-00001-of-00003.safetensors](https://huggingface.co/google/cellgemma-e4b/resolve/6212145e0131d3744171739ea5232afc6aaa7c76/model-00001-of-00003.safetensors) | 4,953,075,430 |
| model | [data/model/model-00002-of-00003.safetensors](https://huggingface.co/google/cellgemma-e4b/resolve/6212145e0131d3744171739ea5232afc6aaa7c76/model-00002-of-00003.safetensors) | 6,069,289,112 |
| model | [data/model/model-00003-of-00003.safetensors](https://huggingface.co/google/cellgemma-e4b/resolve/6212145e0131d3744171739ea5232afc6aaa7c76/model-00003-of-00003.safetensors) | 4,438,775,486 |
| model | [data/model/model.safetensors.index.json](https://huggingface.co/google/cellgemma-e4b/resolve/6212145e0131d3744171739ea5232afc6aaa7c76/model.safetensors.index.json) | 55,978 |
| model | [data/model/tokenizer.json](https://huggingface.co/google/cellgemma-e4b/resolve/6212145e0131d3744171739ea5232afc6aaa7c76/tokenizer.json) | 40,629,537 |
| model | [data/model/tokenizer_config.json](https://huggingface.co/google/cellgemma-e4b/resolve/6212145e0131d3744171739ea5232afc6aaa7c76/tokenizer_config.json) | 822 |
| data | [data/source/drug_metadata.parquet](https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8/metadata/drug_metadata.parquet) | 40,475 |
| data | [data/source/sample_metadata.parquet](https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8/metadata/sample_metadata.parquet) | 65,636 |
| data | [data/source/cell_line_metadata.parquet](https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8/metadata/cell_line_metadata.parquet) | 19,040 |
| data | [data/source/obs_metadata.parquet](https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8/metadata/obs_metadata.parquet) | 2,293,981,573 |
| data | [data/source/CVCL_0023.parquet](https://huggingface.co/datasets/arcinstitute/PIE_tahoe100m/resolve/0d5089a2b4f13239383f135ef8e2db2462a00808/de/CVCL_0023.parquet) | 482,895,984 |
| data | [data/source/PIE.md](https://huggingface.co/datasets/arcinstitute/PIE_tahoe100m/resolve/0d5089a2b4f13239383f135ef8e2db2462a00808/README.md) | 10,477 |
| gguf | [optional/cellgemma-e4b-BF16.gguf](https://huggingface.co/galinilin/cellgemma-e4b-GGUF/resolve/ccd291c8d81b5786a9416e3727b86a7231bad3db/cellgemma-e4b-BF16.gguf) | 15,478,416,928 |
