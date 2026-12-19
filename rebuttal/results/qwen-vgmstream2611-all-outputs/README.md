# Complete Qwen archive for 2,611 vgmstream functions

The model is Qwen3.8-27B with reasoning effort medium, temperature 0, and prompt combination H1-P0. The analysis covers the 2,611 functions in `functions.jsonl`; function indices start at 0 and follow the line order of that file.

| Item | Count |
| --- | ---: |
| Functions | 2611 |
| Raw S0 stage records | 2611 |
| Raw S5 stage records | 2536 |
| Final non-vulnerable predictions | 2433 |
| Final vulnerable predictions | 160 |
| Failures | 18 |

## Lookup and verification

| File or directory | Contents |
| --- | --- |
| `function-index.jsonl` | Final verdict for each function, its S0 path, and all of its S5 paths and parsed results |
| `functions.jsonl` | 2,611 input functions in index order |
| `function-outcomes.json` | Original per-function verdicts and token usage |
| `cache/s0/` | S0 requests, raw model replies for each attempt, parsed results, and usage |
| `cache/s5/` | S5 requests, raw model replies for each attempt, parsed results, and usage |
| `ranking.json`, `route-top10.json` | Reranking and retrieval results |
| `benchmark-lock.json`, `evaluation-lock.json`, `kb-lock.json`, `selection.json` | Data, configuration, and experiment settings |
| `summary.json`, `timing.txt`, `logs/` | Summary, runtime, and execution logs |
| `hpc/`, `snapshot.tar.gz` | Execution files from the run and the snapshot |
| `archive.sha256`, `package-verification.json` | Raw archive checksums and count verification |
| `build_function_index.py` | Script that builds the per-function index and verifies raw files |

Use `function_index` in `function-index.jsonl` to locate the corresponding S0/S5 files. The raw stage records preserve the requests and final model replies saved at the time; thinking text was not saved in the original experiments.
