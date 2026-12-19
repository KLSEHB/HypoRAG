# VulAgent code (final 433-pair version)

This directory contains the code and frozen inputs used for the VulAgent classification-adaptation experiments reported in the rebuttal. The canonical per-pair records and final results are under `results/output/VulAgent/`; they are not duplicated here.

| Base model | Directory | Final valid pairs | VPS | Recall | FPR | Input Tokens/function | Output Tokens/function |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B | `vulagent-medium-20261215` | 433 | 6.70 | 12.93 | 6.24 | 33,839.4 | 23,370.5 |
| GLM-4.5 | `vulagent-glm-4.5-low-20261217` | 433 | 11.32 | 36.72 | 25.40 | 29,698.8 | 1,166.6 |
| DeepSeek-V4-Pro | `vulagent-deepseek-pro-low-20261217` | 433 | 15.47 | 60.28 | 44.80 | 32,415.0 | 29,528.3 |

Final performance metrics are reported as percentages. The final records cover the same 433-pair cohort used in the rebuttal; per-model README/REPORT files contain the underlying outcome counts and formulas. Earlier intermediate checkpoints, logs, old archives, and pre-final summaries are not included in this code-only package.

`SHA256SUMS.txt` lists checksums for every file in this directory (except itself), and `ARCHIVE_MANIFEST.json` records the final valid-pair counts and the hashes of the three final VulAgent JSONL outputs.
