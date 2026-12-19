# VulAgent classification adaptation (GLM-4.5, final 433 pairs)

This directory contains the code, frozen inputs, and final-results documentation for the VulAgent classification-adaptation experiment on **GLM-4.5**. All metrics are based on the same final set of **433 valid pairs**; the final per-pair model outputs are available at `results/output/VulAgent/GLM_VulAgent.jsonl` (relative to the rebuttal root).

This directory belongs to the `code` deliverable and does not include old per-function checkpoints, logs, archives, or old summaries; they are superseded by the final results from the rerun. The final metrics match Table 1 of the rebuttal.

## Directory contents

- `run_glm.py`: main inference script (`glm-4.5`, temperature 0, low); `score_glm.py`: audit and scoring; `base.py`: shared pipeline.
- `partial_status.py`: checkpoint coverage statistics tool.
- `blind.json`, `roles.json`, `answer_key.json`, `test.jsonl`, `manifest.json`: frozen inputs and verification metadata.

## Final results (433 pairs)

| Metric | Value |
|---|---:|
| correct (C) | 91 |
| reverse (R) | 42 |
| both_vulnerable (Bv) | 68 |
| both_safe (Bs) | 232 |
| VPS = (C−R)/433 | 11.32% |
| DecisiveAcc. = C/(C+R) | 68.42% |
| Coverage = (C+R)/433 | 30.72% |
| Recall = (C+Bv)/433 | 36.72% |
| FPR = (R+Bv)/433 | 25.40% |
| Input Tokens/function | 29,698.8 |
| Output Tokens/function | 1,166.6 |

VPS = 11.32%, Recall = 36.72%, FPR = 25.40%, and mean input/output tokens per function are 29,698.8 / 1,166.6, exactly matching Table 1 of the rebuttal.

## Reproduction

Run `run_glm.py` in this directory for inference and `score_glm.py` to audit the final per-pair data. The canonical final results are the unified JSONL under `results/output/VulAgent`.
