"""Keep per-example evaluation metadata out of model-visible S0 inputs."""
import hashlib
import json


INPUT_SCHEMA = "function-only-v1"


def blind_messages(system: str, code: str) -> list[dict[str, str]]:
    if not isinstance(system, str) or not isinstance(code, str):
        raise TypeError("Expected fixed instructions and a source string")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps({"function": code}, ensure_ascii=False)},
    ]


RETRY = {"role": "user", "content": "Return the complete required JSON object for the same input. Keep reasoning private and do not emit prose, Markdown, or partial JSON."}


def check_attempts(row):
    for index, attempt in enumerate(row.get("attempts", [])):
        if attempt.get("request_messages") not in (row["messages"], row["messages"] + [RETRY] * index):
            raise ValueError("Missing or unverified attempt payload")


def checked_rows(rows: list[dict]) -> list[dict]:
    """Check *all* stored attempts, including excluded and superseded rows."""
    for row in rows:
        try:
            check_attempts(row)
            messages = row["messages"]
            code = json.loads(messages[1]["content"])["function"]
            valid = (
                isinstance(code, str)
                and row.get("code", code) == code
                and messages == blind_messages(messages[0]["content"], code)
                and row["input_hash"] == hashlib.sha256(
                    json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
                ).hexdigest()
            )
        except (KeyError, IndexError, TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError("Unverified or legacy S0 input. Use a fresh output directory.")
    return rows

def checked_online(rows):
    """Invalidate pre-isolation S5 outputs even when aggregation runs by itself."""
    for row in rows:
        if row.get("blind_schema") != INPUT_SCHEMA:
            raise ValueError("Legacy online cache. Use a fresh output directory.")
        check_attempts(row)
        digest = hashlib.sha256(json.dumps(row["messages"], ensure_ascii=False, sort_keys=True).encode("utf8")).hexdigest()
        if row.get("input_hash") != digest:
            raise ValueError("Modified online request")
    return rows
