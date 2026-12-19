# Final VulAgent results on GLM-4.5

Model `glm-4.5`, temperature 0, low. The final valid evaluation set is the same 433 pairs.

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
