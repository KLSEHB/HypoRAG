# Final VulAgent results on Qwen3.8-27B

Qwen3.8-27B, temperature 0, seed 42, medium. The final valid evaluation set is the same 433 pairs.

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
