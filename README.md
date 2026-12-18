# CellGemma and the blind drug identification challenge

**Michał Babula · MOSAIC** · Independent retrospective study · 18 December 2026

[Data and weights](DOWNLOADS.md) · [Research paper](published/report.pdf) · [Read on GitHub](published/report.md) · [Supplement](published/supplement.md) · [Protocol](PROTOCOL.md)

## Can a predicted change in gene activity identify the drug?

We removed the drug names from 12 laboratory measurements of how A549 lung cancer cells responded to treatment. We gave Google’s CellGemma each drug’s name, structure, dose and starting cell information. Separate software then compared each prediction with all 12 anonymous measurements and picked the closest match.

**The test recovered 0 of 12 drug identities.** Six drugs lacked enough complete predictions to score. For the other six, the closest match was always the same laboratory profile, **Binimetinib**. Binimetinib’s own prediction was among the six we could not score.

<p align="center"><img src="published/figures/02-matching.png" alt="Six predicted drug profiles have a dot in column four for Binimetinib. Six more rows lacked required predictions. No dot falls on the correct diagonal." width="720"></p>

## What did we learn?

* **The matching method did no better than a simple comparison.** Using the same average response for every drug also picked Binimetinib every time. That approach got one hit because it could score Binimetinib itself. On the six drugs both methods could score, both got zero.
* **Zero was a common outcome under random labeling.** Given the six identical choices, half of all 479,001,600 ways to reassign the labels gave zero hits and half gave one. We found no evidence of better-than-chance identification.
* **More time bought little.** Continuing the same predictions beyond 8,192 tokens took another 78 minutes. One extra prediction finished, for Ipatasertib. Its correct profile moved from tenth to ninth place. No first choice changed.
* **One finding deserves another test.** CellGemma predicts a correction to an average response. Comparing just that correction with the measured changes gave four correct matches out of twelve. This exploratory comparison used a different quantity. A new experiment on independent data would be needed to see if the improvement holds up.

| Measure | Primary · 8,192 tokens | Extended · 12,000 tokens |
|---|---:|---:|
| Usable model outputs | 36/72 | 37/72 |
| Drugs with sufficient coverage | 6/12 | 6/12 |
| Correct first choices | 0/12 | 0/12 |
| Correct profile in the top three | 2/12 | 2/12 |
| Correct drug class | 1/12 | 1/12 |
| Pairs favoring the correct assignment | 2/6 | 2/6 |

For a separate question, we compared each pair of drugs only against one another. The correct pairing scored higher for both evaluable pairs, BRAF and AKT. Four other pairs were missing at least one drug. The BRAF comparison includes an Encorafenib reference based on just one treated cell.

This was a fixed panel in one cell line at 0.5 µM. Some measurements pooled plates. CellGemma trained on Tahoe data, and overlap with these particular examples remains uncertain. This test cannot establish how well a drug treats patients or how the model would perform on new compounds.

## Check the result without a model

Run from the repository root with Python 3.12. This check uses the standard library and makes no network requests.

```sh
python3 scripts/check_published.py
```

It verifies the archived result hashes and recalculates coverage, winners, class matches, pair margins and permutation counts from the published scores. The replay below rebuilds gene-level correlations from the archived predictions and upstream reference data.

| Evidence | Files |
|---|---|
| Study design | [Compounds](published/metadata/panel.json) · [Dose rule](metadata/eligibility.md) · [Statistical plan](analysis/METHODS.md) |
| Trial records and scores | [Primary](published/results/primary_8192.json) · [Extended](published/results/extended_12000.json) · [Change between cutoffs](published/results/comparison.json) |
| Figures | [Design](published/figures/01-design.png) · [Matches](published/figures/02-matching.png) · [Pairs](published/figures/03-pairs.png) · [Chance](published/figures/04-chance.png) · [Extra time](published/figures/05-extension.png) · [Performance](published/figures/06-performance.png) |
| Checks and provenance | [Validation](published/VALIDATION.md) · [Data and chemistry](published/reproducibility/BIOLOGY.md) · [Technical review](published/reproducibility/ML_REVIEW.md) · [Pilot](published/reproducibility/PILOT.md) · [Hashes](published/manifests/) |

## Replay without new inference

[Download the original evidence, datasets and weights](DOWNLOADS.md). The public archives include the original generations, checkpoint prefixes, exclusions, decoded predictions and Tahoe decoder weights. To rebuild both analyses, install the pinned environment and run the replay. It downloads about 589 MB of upstream files, including the measured A549 reference.

```sh
uv sync --frozen --python 3.12
.venv/bin/python scripts/restore.py replay
```

## Running the experiment locally

The original run used Google’s [CellGemma E4B](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76) in BF16 with PyTorch on Apple Metal and the official Tahoe decoder on CPU. The Mac Studio had an M5 Max and 64 GiB of unified memory. The main panel took 4 h 41 min. Median throughput including prompt processing was 31.55 tokens/s. The two pilot calls were excluded from scoring.

Use an Apple Silicon Mac with Metal BF16 support, arm64 Python 3.12, uv, zsh and Google Chrome for offline rendering. Allow space for the model, datasets and dependencies. Setup downloads pinned assets from their original hosts. Review the upstream terms first. To keep weights on another volume, link an existing model directory as `data/model` before setup.

```sh
./experiment setup
./experiment validate
./experiment run
./experiment status
```

The background workflow runs the pilots and 72 draws serially, then analyzes, verifies and renders the outputs. Use `./experiment resume` only after a stopped run. After completion, use `./experiment verify` for the local audit. See [the methods](analysis/METHODS.md) for missing data, ties and randomization.

The published study is under `published/`. Paths inside its original manifests are relative to the original run directory. Fresh runs write to separate, ignored directories such as `results/`, `publication/` and `interactive_report/`. A fresh stochastic run may differ from the published one. The standalone public check is specific to the archived study.

## Data and attribution

[Tahoe-100M](https://huggingface.co/datasets/tahoebio/Tahoe-100M) supplied metadata. [Arc Institute PIE](https://huggingface.co/datasets/arcinstitute/PIE_tahoe100m) supplied measured changes. The large model shards and reference data are available through pinned upstream links. The replay reconstructs the measured subset locally. The code can generate the full local explorer and gene-level figure.

See [CITATION.cff](CITATION.cff), [copyright and reuse terms](LICENSE) and [third-party license](THIRD_PARTY_APACHE_2.txt).
