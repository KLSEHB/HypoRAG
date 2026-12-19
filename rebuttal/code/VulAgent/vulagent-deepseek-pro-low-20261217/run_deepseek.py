"""Checkpointed, categorical VulAgent adaptation on the frozen blind PrimeVul set."""
import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import threading
import time
from collections import Counter
from pathlib import Path

import requests

import base


ROOT = Path(__file__).resolve().parent
URL = "https://api.deepseek.com/chat/completions"
PARAMS = {
    "model": "deepseek-pro",
    "temperature": 0,
    "top_p": 1,
    "thinking": {"type": "enabled"},
    "reasoning_effort": "low",
    "max_tokens": 16384,
}
local = threading.local()
resume_quota = False
resume_service = False
quota_event = threading.Event()
request_gate = threading.Condition()
max_inflight = 12
inflight = 0


class PausedQuota(Exception):
    pass


def save(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(base.compact(value), encoding="utf-8")
    tmp.replace(path)


def is_quota(attempt):
    return (attempt.get("http_status") == 402 or attempt.get("error_code") == "1113"
            or '"code":"1113"' in attempt.get("error_excerpt", ""))


def is_rate_limit(attempt):
    return attempt.get("error_code") == "rate_limit_error"


def acquire_slot():
    global inflight
    with request_gate:
        while inflight >= max_inflight:
            if quota_event.is_set():
                raise PausedQuota()
            request_gate.wait(timeout=1)
        if quota_event.is_set():
            raise PausedQuota()
        inflight += 1


def release_slot():
    global inflight
    with request_gate:
        inflight -= 1
        request_gate.notify_all()


def lower_limit(response_text):
    global max_inflight
    match = re.search(r"concurrency limit of (\d+)", response_text)
    if not match:
        return
    with request_gate:
        new_limit = max(1, int(match.group(1)) - 1)
        if new_limit < max_inflight:
            max_inflight = new_limit
            print("adaptive_concurrency", max_inflight, flush=True)
            request_gate.notify_all()


def infer(messages, spec):
    if not hasattr(local, "session"):
        local.session = requests.Session()
    payload = dict(PARAMS, messages=messages,
                   response_format={"type": "json_schema", "json_schema": {
                       "name": "classification", "strict": True, "schema": spec}})
    attempt = {"start": time.time(), "reasoning_seen": False}
    try:
        acquire_slot()
        try:
            response = local.session.post(
                URL,
                headers={"Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"]},
                json=payload,
                timeout=(20, 600),
            )
        finally:
            release_slot()
        attempt["http_status"] = response.status_code
        if response.status_code != 200:
            body = response.text.lower()
            try:
                attempt["error_code"] = str(response.json().get("error", {}).get("code", ""))
            except ValueError:
                pass
            if "context length" in body or "maximum context" in body or "too long" in body:
                attempt["status"] = "length"
            elif attempt.get("error_code") == "1113" or response.status_code == 402:
                attempt["status"] = "quota"
                quota_event.set()
            elif response.status_code == 429 or response.status_code >= 500:
                attempt["status"] = "service_retryable"
                if attempt.get("error_code") == "rate_limit_error":
                    lower_limit(response.text)
            elif response.status_code in (401, 403):
                attempt["status"] = "authentication"
            elif response.status_code == 402:
                attempt["status"] = "quota"
            else:
                attempt["status"] = "service_error"
            attempt["error_excerpt"] = response.text[:300]
            return attempt
        data = response.json()
        attempt["served_model"] = data.get("model")
        attempt["usage"] = data.get("usage", {})
        choice = data["choices"][0]
        attempt["finish"] = choice.get("finish_reason")
        message = choice.get("message") or {}
        attempt["reasoning_seen"] = bool(message.get("reasoning_content") or message.get("reasoning"))
        raw = message.get("content") or ""
        attempt["raw"] = raw
        if attempt["finish"] == "length":
            attempt["status"] = "length"
        elif attempt["finish"] != "stop":
            attempt["status"] = "incomplete"
        else:
            try:
                attempt["parsed"] = base.validate(spec, raw)
                attempt["status"] = "success"
            except (ValueError, TypeError, AssertionError):
                attempt["status"] = "structure"
    except requests.Timeout:
        attempt["status"] = "timeout"
    except requests.RequestException as exc:
        attempt["status"] = "network"
        attempt["error_type"] = type(exc).__name__
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        attempt["status"] = "malformed_response"
        attempt["error_type"] = type(exc).__name__
    finally:
        attempt["seconds"] = round(time.time() - attempt["start"], 2)
    return attempt


def run_one(row):
    key = row["key"]
    path = ROOT / "out" / (key + ".json")
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "key": key, "calls": {}, "status": "active"
    }
    if (resume_quota and state["status"] in ("service_retryable", "quota") and
            any(is_quota(a) for c in state["calls"].values()
                for a in c["attempts"])):
        state["status"] = "active"
    if (resume_service and state["status"] == "service_retryable" and
            any(is_rate_limit(a) for c in state["calls"].values()
                for a in c["attempts"])):
        state["status"] = "active"
    if state["status"] != "active":
        return state["status"]
    if any(a.get("request_sha256") for c in state["calls"].values() for a in c["attempts"]):
        return "pending_rescue"
    if quota_event.is_set():
        return "paused"

    def call(stage, prior=None):
        messages, spec = base.build(row, stage, prior)
        request_hash = base.digest(base.compact([messages, spec, PARAMS]).encode())
        record = state["calls"].setdefault(stage, {"request_sha256": request_hash, "attempts": []})
        assert record["request_sha256"] == request_hash
        attempts = record["attempts"]
        quota_resume_limit = len(attempts) + 1 if (resume_quota and attempts and
                           is_quota(attempts[-1])) else 0
        service_resume_limit = len(attempts) + 1 if (resume_service and attempts and
                              is_rate_limit(attempts[-1])) else 0
        def retryable():
            if not attempts:
                return True
            last = attempts[-1]
            if quota_resume_limit and is_quota(last) and len(attempts) < quota_resume_limit:
                return True
            if service_resume_limit and is_rate_limit(last) and len(attempts) < service_resume_limit:
                return True
            return last["status"] in ("timeout", "network", "service_retryable") and len(attempts) < 3
        while retryable():
            if quota_event.is_set():
                raise PausedQuota()
            if attempts:
                time.sleep(min(20, 2 ** len(attempts) + random.random()))
            result = infer(messages, spec)
            attempts.append(result)
            save(path, state)
            print(key, stage, result["status"], result.get("usage", {}).get("completion_tokens"), flush=True)
        if attempts[-1]["status"] != "success":
            raise base.Failure(attempts[-1]["status"])
        return attempts[-1]["parsed"]

    try:
        state["prediction"] = base.process(row, call)
        state["status"] = "success"
    except base.Failure as exc:
        state["status"] = str(exc)
    except PausedQuota:
        state["status"] = "active"
    save(path, state)
    print("done", key, state["status"], flush=True)
    return state["status"]


def main():
    global resume_quota, resume_service, max_inflight
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume-quota", action="store_true")
    parser.add_argument("--resume-service", action="store_true")
    args = parser.parse_args()
    resume_quota = args.resume_quota
    resume_service = args.resume_service
    max_inflight = args.workers
    if not os.getenv("DEEPSEEK_API_KEY"):
        raise RuntimeError("DEEPSEEK_API_KEY environment variable is required")
    assert len(base.rows) == 870
    rows = base.rows[:args.limit] if args.limit else base.rows
    print("start", len(rows), PARAMS, flush=True)
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, row): row["key"] for row in rows}
        counts = Counter()
        for future in cf.as_completed(futures):
            counts[future.result()] += 1
            if sum(counts.values()) % 25 == 0:
                print("progress", sum(counts.values()), dict(counts), flush=True)
    print("finished", dict(counts), flush=True)


if __name__ == "__main__":
    main()
