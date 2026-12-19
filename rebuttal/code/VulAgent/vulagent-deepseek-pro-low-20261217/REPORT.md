# Final VulAgent results on DeepSeek-V4-Pro

Model `deepseek-pro`, temperature 0, low.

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
