"""Resume only functions whose 16k response hit the output cap, preserving all attempts."""
import argparse
import concurrent.futures as cf
import json
import os
from collections import Counter
from pathlib import Path

import base
import run_deepseek as engine


ROOT = Path(__file__).resolve().parent
ORIGINAL = dict(engine.PARAMS)
EXPANDED = dict(ORIGINAL, max_tokens=32768)


def request_hash(messages, spec, params):
    return base.digest(base.compact([messages, spec, params]).encode())


def needs_rescue(state):
    expanded_attempts = [a for c in state["calls"].values() for a in c["attempts"]
                         if a.get("request_sha256")]
    return state["status"] == "length" or (state["status"] in
        ("active", "quota", "service_retryable", "timeout", "network") and bool(expanded_attempts))


def run_one(row):
    path = ROOT / "out" / (row["key"] + ".json")
    state = json.loads(path.read_bytes())
    if not needs_rescue(state):
        return state["status"]
    state["status"] = "active"

    def call(stage, prior=None):
        messages, spec = base.build(row, stage, prior)
        old_hash = request_hash(messages, spec, ORIGINAL)
        new_hash = request_hash(messages, spec, EXPANDED)
        record = state["calls"].setdefault(stage, {"request_sha256": new_hash, "attempts": []})
        assert record["request_sha256"] in (old_hash, new_hash)
        attempts = record["attempts"]
        if attempts and attempts[-1]["status"] == "success":
            return attempts[-1]["parsed"]
        if attempts:
            last = attempts[-1]
            if last["status"] not in ("length", "quota", "service_retryable", "timeout", "network"):
                raise base.Failure(last["status"])
            expanded_attempts = [a for a in attempts if a.get("request_sha256") == new_hash]
            if last["status"] == "length" and expanded_attempts:
                raise base.Failure("length")
            if len(expanded_attempts) >= 3:
                raise base.Failure(last["status"])
        if engine.quota_event.is_set():
            raise engine.PausedQuota()
        result = engine.infer(messages, spec)
        result["request_sha256"] = new_hash
        attempts.append(result)
        engine.save(path, state)
        print(row["key"], stage, result["status"], result.get("usage", {}).get("completion_tokens"), flush=True)
        if result["status"] != "success":
            raise base.Failure(result["status"])
        return result["parsed"]

    try:
        state["prediction"] = base.process(row, call)
        state["status"] = "success"
    except base.Failure as exc:
        state["status"] = str(exc)
    except engine.PausedQuota:
        state["status"] = "active"
    engine.save(path, state)
    print("done", row["key"], state["status"], flush=True)
    return state["status"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not os.getenv("DEEPSEEK_API_KEY"):
        raise RuntimeError("DEEPSEEK_API_KEY is required")
    engine.PARAMS = EXPANDED
    engine.max_inflight = args.workers
    targets = [row for row in base.rows
               if (ROOT / "out" / (row["key"] + ".json")).exists() and
               needs_rescue(json.loads((ROOT / "out" / (row["key"] + ".json")).read_bytes()))]
    if args.limit:
        targets = targets[:args.limit]
    print("targets", len(targets), flush=True)
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        counts = Counter(f.result() for f in cf.as_completed([pool.submit(run_one, row) for row in targets]))
    print("finished", dict(counts), flush=True)


if __name__ == "__main__":
    main()
