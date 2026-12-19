"""Run the locked HypoRAG classifiers on the historical vgmstream audit set."""

import json
import sys
from collections import Counter

from api_pipeline.formal435 import BASE, DEFINITION, checked, f, manifest, v, w
from api_pipeline.formal435_evaluate import judgments, usage
from api_pipeline.formal435_online import point_list, report, retrieve, s0task
from api_pipeline.primevul_dev_split import digest


def setup():
    original = f.read_json(BASE / "evaluation-lock.json")
    checksums = original["source"]
    for name, expected in checksums.items():
        if digest((BASE / name).read_bytes()) != expected:
            raise ValueError(f"Original code changed: {name}")
    selection = f.read_json(BASE / "selection.json")
    kb = f.read_json(BASE / "kb-lock.json")
    units = f.read_json(BASE / "knowledge.json")
    if not (
        selection == original["selection"]
        and selection["settings"] == w.SETTINGS
        and selection["taxonomy"] == DEFINITION
        and kb == original["kb"]
        and kb["hash"] == f.stable_hash(units)
        and manifest == original["manifest"]
        and selection["reranker"] == f.read_json(BASE / "reranker-audit.json")["model_sha256"]
    ):
        raise ValueError("Original inference configuration mismatch")
    h, p = selection["winner"].split("-")
    path = BASE / "functions.jsonl"
    records = f.read_jsonl(path)
    if len(records) != 2611:
        raise ValueError("Unexpected function count")
    if any(set(r) != {"code"} or not r["code"].strip() for r in records):
        raise ValueError("Input must contain only nonempty function text")
    lock = {
        "source_lock": digest((BASE / "evaluation-lock.json").read_bytes()),
        "cohort_sha256": digest(path.read_bytes()),
        "runner_sha256": digest((BASE / "hpc/vgmstream_benchmark.py").read_bytes()),
        "launcher_sha256": digest((BASE / "hpc/vgmstream_audit.slurm").read_bytes()),
        "settings": w.SETTINGS,
        "prompt_choice": selection["winner"],
        "functions": len(records),
        "knowledge": len(units),
        "empty_policy": "S0 [] or JSON {} is benign; blank text and other validation failures are invalid",
    }
    v.frozen("benchmark-lock.json", lock)
    return records, units, h, p


def generate_tasks(records, h):
    for idx, row in enumerate(records):
        stage, key, messages, validate = s0task(h, idx, "function", row["code"])

        def accept_empty_object(doc, original=validate):
            if doc == {}:
                return {"hypotheses": []}
            return original(doc)

        yield idx, (stage, key, messages, accept_empty_object)


def materialize(records, h):
    sides = {}
    points = []
    for idx, task in generate_tasks(records, h):
        entry = checked(task)
        sides[idx] = entry
        points.extend(point_list(task[1], idx, records[idx]["code"], entry))
    return sides, points


def verify_cache(stage, rows):
    expected = {r["key"] for r in rows}
    if {p.stem for p in (BASE / "cache" / stage).glob("*.json")} != expected:
        raise ValueError(f"Unexpected task coverage in {stage}")


def summarize(sides, points, s5, p):
    verify_cache("s0", sides.values())
    verify_cache("s5", s5.values())
    fun = {}
    counts = Counter()
    empty = Counter()
    totals = Counter()
    for idx, row in sides.items():
        result = report.function(row, p, s5)
        if result is None:
            label = "failed"
        else:
            label = "vulnerable" if result["positive"] else "benign"
            totals.update({k: val for k, val in result.items() if k != "positive"})
            if not row["parsed"]["hypotheses"]:
                doc = f.extract_json_object(row["attempts"][-1]["raw_output"])
                empty["object" if doc == {} else "list"] += 1
        counts[label] += 1
        fun[idx] = {"verdict": label, "s0": row["status"], "usage": result}
    summary = {
        "total_functions": len(sides),
        "outcomes": {label: counts[label] for label in ("vulnerable", "benign", "failed")},
        "empty_hypothesis_benign": empty,
        "s5_tasks": len(points),
        "valid_token_means": {
            k: val / (counts["vulnerable"] + counts["benign"]) for k, val in totals.items()
        },
        "s0": usage(sides.values()),
        "s5": usage(s5.values()),
    }
    v.frozen("summary.json", summary)
    v.frozen("function-outcomes.json", fun)
    print(json.dumps(summary), flush=True)


def main():
    stage, *args = sys.argv[1:]
    records, units, h, p = setup()
    if stage == "prepare":
        tasks = list(generate_tasks(records, h))
        if len({task[1] for _, task in tasks}) != 2611:
            raise ValueError("Duplicate task key")
        for idx, task in tasks:
            expected = records[idx]["code"]
            if json.loads(task[2][1]["content"]) != {"function": expected}:
                raise ValueError("Unexpected S0 input")
        print("Frozen", len(records), len(units), h, p, flush=True)
        return
    if stage == "s0":
        w.work(stage, [task for _, task in generate_tasks(records, h)], *args)
        return

    sides, points = materialize(records, h)
    if stage == "retrieve":
        if points:
            metadata = {q: {"project": "vgmstream", "cve": None} for q, _, _, _ in points}
            retrieve(units, points, metadata, False)
        print(f"Retrieval complete for {len(points)} hypotheses", flush=True)
        return
    tasks = list(judgments(units, points, p)) if points else []
    if stage == "s5":
        if tasks:
            w.work(stage, tasks, *args)
    elif stage == "report":
        summarize(sides, points, {task[1]: checked(task) for task in tasks}, p)
    else:
        raise ValueError(f"Unknown stage {stage}")


if __name__ == "__main__":
    main()
