"""Build an index over the archived Qwen function-level outputs."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
functions = [json.loads(line) for line in (ROOT / "functions.jsonl").open(encoding="utf-8")]
outcomes = json.loads((ROOT / "function-outcomes.json").read_text(encoding="utf-8"))
by_code = defaultdict(list)
for idx, item in enumerate(functions):
    by_code[item["code"]].append(idx)
assert len(functions) == len(outcomes) == 2611

index = [
    {"function_index": idx, "verdict": outcomes[str(idx)]["verdict"],
     "s0": None, "s5": [], "usage": outcomes[str(idx)].get("usage")}
    for idx in range(len(functions))
]

for path in sorted((ROOT / "cache" / "s0").glob("*.json")):
    record = json.loads(path.read_text(encoding="utf-8"))
    code = json.loads(record["messages"][-1]["content"])["function"]
    candidates = by_code[code]
    if len(candidates) == 1:
        idx = candidates[0]
    else:
        completion = next(
            (attempt.get("usage") or {}).get("completion_tokens")
            for attempt in reversed(record["attempts"])
            if attempt.get("usage")
        )
        matches = [
            i for i in candidates
            if outcomes[str(i)].get("usage", {}).get("completion_tokens") == completion
            and index[i]["s0"] is None
        ]
        assert len(matches) == 1, (path, candidates, completion)
        idx = matches[0]
    assert index[idx]["s0"] is None
    index[idx]["s0"] = {
        "path": path.relative_to(ROOT).as_posix(),
        "status": record["status"],
        "parsed": record.get("parsed"),
        "attempts": len(record["attempts"]),
    }

for path in sorted((ROOT / "cache" / "s5").glob("*.json")):
    record = json.loads(path.read_text(encoding="utf-8"))
    code = record["messages"][-1]["content"].split("[Current Code]\n```c\n", 1)[1].split("\n```", 1)[0]
    candidates = by_code[code]
    assert len(candidates) == 1, (path, candidates)
    idx = candidates[0]
    index[idx]["s5"].append({
        "path": path.relative_to(ROOT).as_posix(),
        "status": record["status"],
        "parsed": record.get("parsed"),
        "attempts": len(record["attempts"]),
    })

assert all(item["s0"] for item in index)
assert sum(len(item["s5"]) for item in index) == 2536
with (ROOT / "function-index.jsonl").open("w", encoding="utf-8") as handle:
    for item in index:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")

verification = {
    "functions": len(index),
    "s0_records": sum(item["s0"] is not None for item in index),
    "s5_records": sum(len(item["s5"]) for item in index),
    "outcomes": dict(Counter(item["verdict"] for item in index)),
    "raw_archive_files": 0,
}
with (ROOT / "archive.sha256").open(encoding="utf-8") as handle:
    for line in handle:
        digest, relative = line.rstrip("\n").split("  ", 1)
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest, relative
        verification["raw_archive_files"] += 1
(ROOT / "package-verification.json").write_text(
    json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(verification, ensure_ascii=False))
