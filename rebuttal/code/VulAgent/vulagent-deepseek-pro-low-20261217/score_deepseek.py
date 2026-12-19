"""Audit saved categorical calls and score only complete official PrimeVul pairs."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

import base
import run_deepseek


ROOT = Path(__file__).resolve().parent


def usage(state):
    total = Counter()
    for call in state["calls"].values():
        u = next((a["usage"] for a in reversed(call["attempts"]) if a.get("usage")), None)
        if u:
            total.update({k: u.get(k, 0) for k in ("prompt_tokens", "completion_tokens")})
    return total


def audit(row, state):
    assert state["key"] == row["key"] and state["status"] != "active"
    seq = []

    def access(stage, prior=None):
        seq.append(stage)
        messages, spec = base.build(row, stage, prior)
        record = state["calls"][stage]
        expected = base.digest(base.compact([messages, spec, run_deepseek.PARAMS]).encode())
        expanded = base.digest(base.compact([messages, spec,
            dict(run_deepseek.PARAMS, max_tokens=32768)]).encode())
        assert record["request_sha256"] in (expected, expanded)
        attempts = record["attempts"]
        assert len(attempts) >= 1
        assert all(a["status"] in ("timeout", "network", "service_retryable", "quota", "length")
                   for a in attempts[:-1])
        assert all(a.get("request_sha256", record["request_sha256"]) in (expected, expanded)
                   for a in attempts)
        last = attempts[-1]
        if last["status"] != "success":
            raise base.Failure(last["status"])
        assert last["finish"] == "stop"
        assert base.validate(spec, last["raw"]) == last["parsed"]
        return last["parsed"]

    try:
        prediction = base.process(row, access)
    except base.Failure as exc:
        assert str(exc) == state["status"] and "prediction" not in state
    else:
        assert state["status"] == "success" and state["prediction"] is prediction
    assert seq == list(state["calls"])


def measure(pairs, states):
    valid = []
    for pair in sorted(pairs, key=lambda x: x["idx"]):
        positive, negative = states[pair["positive"]], states[pair["negative"]]
        if positive["status"] == negative["status"] == "success":
            valid.append((int(positive["prediction"]), int(negative["prediction"]),
                          usage(positive) + usage(negative),
                          len(positive["calls"]) + len(negative["calls"])))
    n = len(valid)
    if not n:
        return {"total": len(pairs), "valid": 0}
    counts = Counter((v, f) for v, f, _, _ in valid)
    correct, reverse = counts[1, 0], counts[0, 1]
    delta = np.array([v - f for v, f, _, _ in valid])
    boot = delta[np.random.default_rng(42).integers(n, size=(10000, n))].mean(axis=1)
    return {
        "total": len(pairs), "valid": n, "correct": correct, "reverse": reverse,
        "both_vulnerable": counts[1, 1], "both_benign": counts[0, 0],
        "A": (correct + reverse) / n,
        "B": correct / (correct + reverse) if correct + reverse else None,
        "NPDS": (correct - reverse) / n,
        "bootstrap95": np.quantile(boot, [.025, .975]).tolist(),
        "FPR": (reverse + counts[1, 1]) / n,
        "TPR": (correct + counts[1, 1]) / n,
        "calls_per_function": sum(k for _, _, _, k in valid) / (2 * n),
        "prompt_tokens_per_function": sum(u["prompt_tokens"] for _, _, u, _ in valid) / (2 * n),
        "completion_tokens_per_function": sum(u["completion_tokens"] for _, _, u, _ in valid) / (2 * n),
    }


def main():
    pairs = base.load("answer_key.json", "9e19230d3fe2044686a9de3234abb0bebe8d8415fd35e25f7352fb7ef50557a7")
    states = {row["key"]: json.loads((ROOT / "out" / (row["key"] + ".json")).read_bytes())
              for row in base.rows}
    assert {k for p in pairs for k in (p["positive"], p["negative"])} == set(states)
    for row in base.rows:
        audit(row, states[row["key"]])
    attempts = [a for s in states.values() for c in s["calls"].values() for a in c["attempts"]]
    results = {
        "settings": run_deepseek.PARAMS,
        "length_rescue": {"max_tokens": 32768,
                          "functions_attempted": sum(any(a.get("request_sha256") for c in s["calls"].values()
                                                       for a in c["attempts"]) for s in states.values()),
                          "attempts": sum(a.get("request_sha256") is not None for a in attempts)},
        "functions": dict(Counter(s["status"] for s in states.values())),
        "attempts": dict(Counter(a["status"] for a in attempts)),
        "reasoning_seen": sum(a.get("reasoning_seen", False) for a in attempts),
        "recorded_tokens": {k: sum(a.get("usage", {}).get(k, 0) for a in attempts)
                            for k in ("prompt_tokens", "completion_tokens")},
        "official": measure(pairs, states),
        "same_commit": measure([p for p in pairs if p["same_commit"]], states),
    }
    (ROOT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
