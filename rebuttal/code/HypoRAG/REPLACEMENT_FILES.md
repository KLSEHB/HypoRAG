# HypoRAG replacement files

Copy the files in `FILE_HASHES.json` into the repository root, preserving relative paths. The formal runner accepts official PrimeVul-v0.1 paired files with `--primevul-paired-dir`; it applies `config/excluded_samples.csv` by default.

The default mechanism taxonomy and prompts follow `config/formal435_selection.json` (`conservative_v1` S0, `baseline` S5). `config/validation_selection.json` retains the earlier 50-pair development selection (`case-mapped` S5).

Run the preprocessing check with `python api_pipeline/primevul_preprocess.py <official-paired-dir> <new-output-dir> --excluded-samples-csv config/excluded_samples.csv`.
