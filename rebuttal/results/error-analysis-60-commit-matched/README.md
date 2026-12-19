# HypoRAG error analysis (60 cases)

We performed case-by-case error attribution for 30 false positives (FP) and 30 false negatives (FN) from Qwen3.8-27B. Attribution followed the order single-function context sufficiency, hypothesis generation, knowledge retrieval, and hypothesis judgment. Each case was assigned only to the first applicable failure category.

| Primary cause of failure | FP (30) | FN (30) |
| --- | ---: | ---: |
| Insufficient context information within single-function | 24 (80.0%) | 20 (66.7%) |
| No hypothesis identifying the actual vulnerability was generated | — | 7 (23.3%) |
| Retrieved knowledge was entirely irrelevant or clearly misleading | 0 (0%) | 0 (0%) |
| The model still judged the hypothesis incorrectly after the above factors were excluded | 6 (20.0%) | 3 (10.0%) |

`tables/cases.csv` contains the case-by-case attribution for all 60 cases. `evidence/cases.jsonl`, `evidence/sample-pairs.jsonl`, and `evidence/retrieved-knowledge.jsonl` preserve the code, hypotheses, validation results, and knowledge evidence. `raw-model-records/` contains the corresponding raw S0/S5 requests and model outputs. `run-metadata/` contains the experimental configuration. `sample.json` records sample information.
