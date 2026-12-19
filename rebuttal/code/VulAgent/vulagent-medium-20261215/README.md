# VulAgent classification adaptation (Qwen3.8-27B, final 433 pairs)

This directory contains the code, frozen inputs, and final-results documentation for the VulAgent classification-adaptation experiment on **Qwen3.8-27B**. All metrics are based on the same final set of **433 valid pairs**; the final per-pair model outputs are available at `results/output/VulAgent/Qwen_VulAgent.jsonl` (relative to the rebuttal root).

This directory belongs to the `code` deliverable and does not include old per-function checkpoints, logs, archives, or old summaries; they are superseded by the final results from the rerun. The final metrics match Table 1 of the rebuttal.

## Directory contents

- `run.py`: main inference script (temperature 0, seed 42, medium).
- `static_shards.py`: mutually exclusive sharded version; `score.py`: stage-by-stage audit and scoring; `check.py`: pipeline self-check; `prepare.py`: sample and context preprocessing.
- `blind.json`, `roles.json`, `answer_key.json`, `test.jsonl`, `manifest.json`: frozen inputs and verification metadata.
- `source/`: upstream VulAgent reference files; `run.slurm` and related files are experiment configurations.

## Final results (433 pairs)

| Metric | Value |
|---|---:|
| correct (C) | 44 |
| reverse (R) | 15 |
| both_vulnerable (Bv) | 12 |
| both_safe (Bs) | 362 |
| VPS = (C−R)/433 | 6.70% |
| DecisiveAcc. = C/(C+R) | 74.58% |
| Coverage = (C+R)/433 | 13.63% |
| Recall = (C+Bv)/433 | 12.93% |
| FPR = (R+Bv)/433 | 6.24% |
| Input Tokens/function | 33,839.4 |
| Output Tokens/function | 23,370.5 |

VPS = 6.70%, Recall = 12.93%, FPR = 6.24%, and mean input/output tokens per function are 33,839.4 / 23,370.5, exactly matching Table 1 of the rebuttal.

## Reproduction

Install the dependencies and prepare the same frozen inputs in this directory before running inference. The scoring results should match the metrics above. Historical archive scripts are not used to generate the final results.
