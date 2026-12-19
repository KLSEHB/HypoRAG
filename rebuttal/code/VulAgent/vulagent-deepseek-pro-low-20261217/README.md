# VulAgent classification adaptation (DeepSeek-V4-Pro, final 433 pairs)

This directory contains the code, frozen inputs, and final-results documentation for the VulAgent classification-adaptation experiment on **DeepSeek-V4-Pro**. The final per-pair model outputs are available at `results/output/VulAgent/DeepSeek_VulAgent.jsonl` (relative to the rebuttal root).

## Directory contents

- `run_deepseek.py`: main inference script (`deepseek-pro`, temperature 0, low); `rescue_length.py`: retry runs for the length limit; `score_deepseek.py`: audit and scoring; `base.py`: shared pipeline.
- `partial_status.py`: checkpoint coverage statistics tool.
- `blind.json`, `roles.json`, `answer_key.json`, `test.jsonl`, `manifest.json`: frozen inputs and verification metadata.

## Final results (433 pairs)

| Metric | Value |
|---|---:|
| correct (C) | 103 |
| reverse (R) | 36 |
| both_vulnerable (Bv) | 158 |
| both_safe (Bs) | 136 |
| VPS = (C−R)/433 | 15.47% |
| DecisiveAcc. = C/(C+R) | 74.10% |
| Coverage = (C+R)/433 | 32.10% |
| Recall = (C+Bv)/433 | 60.28% |
| FPR = (R+Bv)/433 | 44.80% |
| Input Tokens/function | 32,415.0 |
| Output Tokens/function | 29,528.3 |
