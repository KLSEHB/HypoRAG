"""Summarize checkpoint coverage without assigning labels to incomplete pairs."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import base


root = Path(__file__).resolve().parent
states = {p.stem: json.loads(p.read_bytes()) for p in (root / "out").glob("*.json")}
key = base.load("answer_key.json", "9e19230d3fe2044686a9de3234abb0bebe8d8415fd35e25f7352fb7ef50557a7")
attempts = [a for s in states.values() for c in s["calls"].values() for a in c["attempts"]]
report = {
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "functions_total": len(base.rows),
    "functions_started": len(states),
    "functions_unstarted": len(base.rows) - len(states),
    "function_status": dict(Counter(s["status"] for s in states.values())),
    "calls_checkpointed": sum(len(s["calls"]) for s in states.values()),
    "attempt_status": dict(Counter(a["status"] for a in attempts)),
    "recorded_tokens": {k: sum(a.get("usage", {}).get(k, 0) for a in attempts)
                        for k in ("prompt_tokens", "completion_tokens")},
    "complete_pairs": sum(p["positive"] in states and p["negative"] in states and
                          states[p["positive"]]["status"] == states[p["negative"]]["status"] == "success"
                          for p in key),
}
(root / "partial_status.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
