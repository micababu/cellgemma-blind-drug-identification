# Technical pilot · 4EGI-1

On 18 December 2026 both calls used source 0, seed 42, 0.5 µM and the deposited molecular representation. Each received the same 4,143 input tokens. Neither pilot enters the study analysis.

The two outputs match token for token and yield identical decoded expression changes. Both ended naturally at token 1,509, with no unknown or malformed entries. Each retained 741 genes after collapsing 13 same-sign duplicates. Both had zero conflicts. An independent NumPy reconstruction matched the saved residuals within a maximum absolute error of 2.63e-07.

| Call | First token (s) | Generated tokens | Total time (s) | Tokens/s | Peak sampled Metal driver GiB |
|---|---:|---:|---:|---:|---:|
| 1 | 2.096 | 1509 | 47.20 | 31.97 | 18.19 |
| 2 | 0.773 | 1509 | 45.03 | 33.51 | 18.19 |

At the faster pilot duration, 72 calls would take 54.0 minutes. At the mean duration, they would take 55.3 minutes. Generating all 864,000 allowed tokens at the slower pilot throughput would take 7.51 hours. These scenarios exclude loading and downstream processing. Long-context speed may differ. The pilot did not reach 8,192 tokens. It cannot verify long-context stability or establish any drug-matching result.

Source evidence is in pilot/summary.json, the two full pilot records, the QC and array files and logs/events.jsonl.
