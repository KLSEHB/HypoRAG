import os
import re
import json
import traceback
import logging
from logging import FileHandler, StreamHandler
from openai import OpenAI
from collections import defaultdict
import json, os, traceback, logging


# Configuration
PROMPT_ROOT = os.path.join(os.path.dirname(__file__), "prompt_template")
JSONL_PATH = "test.jsonl"
RESULT_DIR = "resultGPT40-40-80"
OUT_PATH = os.path.join(RESULT_DIR, "results.txt")
MODEL = "gpt4o"
LocalProofAgent = "LocalProofAgent"
BACKENDS = {
    "gpt4o": dict(
        base_url="https://api.yesapikey.com/v1",
        key=os.environ["VULAGENT_API_KEY"],
        model="gpt-4o-2024-11-20"

    )
}
META_AGENT = "MetaAgent"
AGGREGATOR_AGENT = "AggregatorAgent"
SYMBOLIC_EXECUTOR = "SymbolicExecutorAgent"
FINAL_VALIDATOR = "FinalValidatorAgent"

# Available analysis agents.
STATIC_AGENT_POOL = [
    "AnalyzerAgent", "BehaviorAnalyzerAgent","BaseAgent",
    "CryptoConfigAgent", "AuthFlowAgent", "FilePermissionAgent","BaseAgent","FormatStringAgent", "MemoryLayoutAgent", "ConcurrencyAnalyzerAgent", "ErrorHandlingAgent", "CodeInjectionAgent"
]


# Logging
os.makedirs(RESULT_DIR, exist_ok=True)
LOG_PATH = os.path.join(RESULT_DIR, "vulagent.log")
logger = logging.getLogger("vulagent")
logger.setLevel(logging.INFO)
fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
file_h = FileHandler(LOG_PATH, mode="a", encoding="utf-8"); file_h.setFormatter(fmt)
console_h = StreamHandler(); console_h.setFormatter(fmt)
logger.addHandler(file_h); logger.addHandler(console_h)
logging.getLogger("httpx").setLevel(logging.WARNING)


# Model requests
DEFAULT_SAMPLING = dict(temperature=0.0)

AGENT_SAMPLING_PROFILE = {
    "AnalyzerAgent":          dict(temperature=0.0),
    "BehaviorAnalyzerAgent":  dict(temperature=0.0),
    "MemoryLayoutAgent":      dict(temperature=0.0),
    "CryptoConfigAgent":      dict(temperature=0.0),
    "AuthFlowAgent":          dict(temperature=0.0),
    "FilePermissionAgent":    dict(temperature=0.0),
    "MetaAgent":              dict(temperature=0.0),
    "LocalProofAgent":        dict(temperature=0.0),
    "UnifiedPrunerAgent":     dict(temperature=0.0),
    "SymbolicExecutorAgent":  dict(temperature=0.0),
    "PathPrunerAgent":        dict(temperature=0.0),
    "FinalValidatorAgent":    dict(temperature=0.0)
}


def call_llm(prompt: str, agent_name: str, backend: str = "gpt4o") -> str:
    sampling = {
        **DEFAULT_SAMPLING,
        **AGENT_SAMPLING_PROFILE.get(agent_name, {})
    }
    temperature = sampling["temperature"]
    top_p = sampling.get("top_p", 1.0)

    cfg = BACKENDS[backend]
    client = OpenAI(api_key=cfg["key"], base_url=cfg["base_url"])

    messages = [
        {"role": "system", "content": "Please output strictly in JSON format. Only output the JSON object."},
        {"role": "user", "content": prompt}
    ]

    try:
        response = client.chat.completions.create(
            model=cfg["model"],
            messages=messages,
            temperature=temperature,
            top_p=top_p,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        # Log the exception type and message.
        logger.error("LLM request failed (%s)", type(e).__name__)
        logger.error("Exception details: %s", str(e))

        # Some exceptions also carry a response body.
        if hasattr(e, 'response') and e.response is not None:
            try:
                logger.error("Error response body: %s", e.response.text)
            except Exception:
                pass

        return "ERROR: LLM call failed"


# Response parsing
def load_prompt(agent: str) -> str:
    with open(os.path.join(PROMPT_ROOT, f"{agent}.txt"), encoding="utf-8") as fp:
        return fp.read()

codeblock_re = re.compile(r"```(?:json|[a-zA-Z]+)?\s*([\s\S]*?)\s*```", re.I)


def strip_codeblock(txt: str) -> str:
    """Extract JSON text from a fenced block or a plain response."""
    s = (txt or "").strip()

    # Prefer the contents of a matched pair of Markdown fences.
    m = codeblock_re.search(s)
    if m:
        return m.group(1).strip()

    # Remove standalone fences, including an unmatched closing fence.
    s = re.sub(r"^\s*```\s*$", "", s, flags=re.M).strip()

    # Keep the text between the outermost JSON delimiters.
    starts = [i for i in (s.find("{"), s.find("[")) if i != -1]
    if starts:
        start = min(starts)
        end = max(s.rfind("}"), s.rfind("]"))
        if end != -1 and end > start:
            return s[start:end + 1].strip()

    return s


def safe_parse(txt: str):
    """Parse the response as JSON and retry once without surrounding text."""
    s = strip_codeblock(txt)
    try:
        return json.loads(s)
    except Exception:
        # Retry with only the outermost object or array.
        starts = [i for i in (s.find("{"), s.find("[")) if i != -1]
        if starts:
            start = min(starts)
            end = max(s.rfind("}"), s.rfind("]"))
            if end != -1 and end > start:
                cand = s[start:end + 1].strip()
                try:
                    return json.loads(cand)
                except Exception:
                    pass
    return None


# Context data
PRIMEVUL_PATH = os.path.join(os.path.dirname(__file__), "primevul_zh_format_complete.json")

_primevul_cache = None  # Reuse the dataset across calls.


def _normalize_code(s: str) -> str:
    """Normalize whitespace and escaped quotes before comparing source text."""
    if not s:
        return ""
    # Normalize line endings and whitespace.
    s = re.sub(r"\s+", "", s)
    # Normalize escaped quotes.
    s = s.replace("\\\"", "\"").replace("\\\'", "'")
    return s


def _load_primevul_dataset(path: str):
    """Cache the PrimeVul records, returning an empty list if loading fails."""
    global _primevul_cache
    if _primevul_cache is not None:
        return _primevul_cache
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                _primevul_cache = data
            else:
                # Some datasets wrap the records in a dictionary.
                _primevul_cache = data.get("data", []) if isinstance(data, dict) else []
    except Exception as e:
        logger.warning("Failed to load the PrimeVul dataset: %s", e)
        _primevul_cache = []
    return _primevul_cache


def extract_code_context_from_primevul(current_raw_code: str, path: str = PRIMEVUL_PATH) -> str:
    """Return the context for the first matching method, or an empty string.

    Compare unnumbered source text against both versions of each method.
    Use a short summary when the matching record has no context.
    """
    dataset = _load_primevul_dataset(path)
    if not dataset or not current_raw_code:
        return ""

    norm_cur = _normalize_code(current_raw_code)

    def match_methods(items):
        """Check whether any method matches the normalized source text."""
        if not isinstance(items, list):
            return False, "", ""
        for m in items:
            try:
                snippet = _normalize_code(m.get("raw_code", ""))
                if snippet and snippet in norm_cur:
                    return True, "", ""  # The caller reads the context from the matching record.
            except Exception:
                continue
        return False, "", ""

    for rec in dataset:
        try:
            code_ctx = rec.get("code_context", "") or rec.get("codeContext", "")
            # Check both versions of the method.
            vb = rec.get("vulnerableMethods_before", [])
            va = rec.get("vulnerableMethods_after", [])

            hit_b, _, _ = match_methods(vb)
            hit_a, _, _ = match_methods(va)
            if hit_b or hit_a:
                # Use a short summary if the matching record has no context.
                if not code_ctx:
                    repo = rec.get("repository", "")
                    code_ctx = f"[repo:{repo}] "
                return code_ctx
        except Exception:
            # Skip malformed records.
            continue
    return ""


def build_agent_payload(outputs: dict) -> str:
    payload = {}
    for ag, out in outputs.items():
        raw = out or ""
        parsed = safe_parse(strip_codeblock(raw))
        payload[ag] = {"raw": raw, "parsed": parsed if isinstance(parsed, (dict, list)) else None}
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


import re, json


# Source formatting
def has_line_prefix(line: str) -> bool:
    """Check for a line number prefix such as '  17: '."""
    return bool(re.match(r"\s*\d+:\s", line))


def add_line_numbers(src: str, fmt: str = "{:>4d}: ") -> str:
    return "\n".join(fmt.format(i) + l for i, l in enumerate(src.splitlines(), 1))


# Single-sample analysis
def analyse(src_code: str, proj: str,name: str,url: str):
    res = {}

    # Prepare the source with and without line numbers.
    clean = "\n".join(
        l.split(":", 1)[-1] if has_line_prefix(l) else l
        for l in src_code.splitlines()
    )
    raw_code      = clean.rstrip("\n")  # Original line numbering removed.
    numbered_code = add_line_numbers(raw_code)  # Line numbers added for reference.
    line_map      = {i: l for i, l in enumerate(raw_code.splitlines(), 1)}

    # Select the agents for this sample.
    meta_prompt  = load_prompt(META_AGENT).replace("{code}", numbered_code)

    meta_raw     = call_llm(meta_prompt, agent_name=META_AGENT)
    meta_dict    = safe_parse(strip_codeblock(meta_raw)) or {}
    active_agents = meta_dict.get("activated_agents", ["AnalyzerAgent", "BehaviorAnalyzerAgent"])
    active_agents = list(dict.fromkeys(active_agents))  # Preserve the order of the first occurrence.

    res[META_AGENT]      = meta_raw
    res["active_agents"] = active_agents

    # Collect responses from the selected agents.
    raw_agent_outputs = {}
    for ag in active_agents:
        ag_prompt = load_prompt(ag).replace("{function_code}", numbered_code)
        ag_out    = call_llm(ag_prompt, agent_name=ag)

        raw_agent_outputs[ag] = ag_out
        res[ag] = ag_out

    # Combine the responses.
    agg_prompt = (
        load_prompt(AGGREGATOR_AGENT)
        .replace("{code}", numbered_code)
        .replace("{all_agent_outputs}", build_agent_payload(raw_agent_outputs))
    )

    agg_raw   = call_llm(agg_prompt, agent_name=AGGREGATOR_AGENT)
    agg_clean = strip_codeblock(agg_raw)
    agg_dict  = safe_parse(agg_clean) or {}

    res["AggregatorAgent"] = agg_dict
    confirmed_issues = (
        agg_dict if isinstance(agg_dict, list)
        else agg_dict.get("confirmed_issues", [])
    )

    if not confirmed_issues:
        res["FinalValidatorAgent"]     = {"vulnerability_reported": False}
        res["final_vulnerability_reported"] = False
        return res

    # Keep the report as plain text between stages.
    sym_prompt = (
        load_prompt(SYMBOLIC_EXECUTOR)
        .replace("{function_code}", numbered_code)
        .replace("{report_text}", json.dumps({"confirmed_issues": confirmed_issues},  ensure_ascii=False,
                                               sort_keys=True, separators=(",", ":")))
    )
    sym_raw = call_llm(sym_prompt, agent_name=SYMBOLIC_EXECUTOR)
    se_report_text = (sym_raw or "").strip()
    res['TriggerPlannerAgent'] = se_report_text

    # Review the combined report.
    code_context = extract_code_context_from_primevul(raw_code, PRIMEVUL_PATH)
    unified_prompt = (
        load_prompt("UnifiedPrunerAgent")
        .replace("{function_code}", numbered_code)
        .replace("{name}", name)
        .replace("{report_text}", se_report_text)
        .replace("{code_context}", code_context)
    )
    unified_raw = call_llm(unified_prompt, agent_name="UnifiedPrunerAgent")
    full_report_text = (unified_raw or "").strip()

    # Parse the final response and record the verdicts.
    final_prompt = (
        load_prompt(FINAL_VALIDATOR)
        .replace("{function_code}", numbered_code)
        .replace("{full_report_text}", full_report_text)
        .replace("{code_context}", code_context)
    )
    final_raw = call_llm(final_prompt, agent_name=FINAL_VALIDATOR)
    final_clean = strip_codeblock(final_raw)

    try:
        final_dict = safe_parse(final_clean)
    except Exception as e:
        logger.exception("Failed to parse FinalValidator output: %s", e)
        final_dict = {}


    # Normalize field names for compatibility with earlier results.
    issues = (final_dict or {}).get("confirmed_issues") or (final_dict or {}).get("reported_issues") or []

    valid_cwes = [issue.get("cwe") for issue in issues if issue.get("Is it valid?") == "Yes"]


    final_output = {
        "confirmed_issues": issues,
        "vulnerability_reported": bool(valid_cwes),
        "cwe_list": valid_cwes or None
    }

    res["FinalValidatorAgent"] = {
        "vulnerability_reported": final_output["vulnerability_reported"],
        "per_issue_reports": [{
            "ProtectionAgent_output": full_report_text,
            "FinalValidatorAgent_raw": final_raw,
            "confirmed_issues": final_output["confirmed_issues"]
        }]
    }

    res["final_vulnerability_reported"] = final_output["vulnerability_reported"]
    res["FinalValidatorAgent"]["cwe_list"] = final_output["cwe_list"]

    return res


def compute_metrics(pred, gt):
    TP = FP = FN = TN = 0
    for idx, pred_label in pred.items():
        if idx not in gt:
            continue  # Skip predictions that have no reference label.
        true_label = gt[idx]
        if true_label == 1 and pred_label == 1:
            TP += 1
        elif true_label == 0 and pred_label == 1:
            FP += 1
        elif true_label == 1 and pred_label == 0:
            FN += 1
        elif true_label == 0 and pred_label == 0:
            TN += 1

    precision = TP / (TP + FP) if (TP + FP) else 0
    recall = TP / (TP + FN) if (TP + FN) else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) else 0
    acc = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) else 0
    false_positive_rate = FP / (FP + TN) if (FP + TN) else 0
    false_negative_rate = FN / (FN + TP) if (FN + TP) else 0

    return {
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "TN": TN,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Accuracy": acc,
        "False Positive Rate": false_positive_rate,
        "False Negative Rate": false_negative_rate
    }


# Batch processing
from concurrent.futures import ThreadPoolExecutor, as_completed

BATCH_SIZE = 20  # Samples per batch.
MAX_WORKERS = 6  # Maximum number of worker threads.


def load_jsonl_stream(path):
    """Yield JSONL records without loading the entire file into memory."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                logger.error("Failed to parse JSON: %s", line[:160])
                continue


def chunked(iterable, size):
    """Yield batches of at most size records from the iterator."""
    buf = []
    for item in iterable:
        buf.append(item)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


def process_one(rec, result_dir, out_path):
    """Process one sample and return (idx, pred, target, status).

    The worker writes the sample JSON. The main thread writes results.txt.
    """
    code = rec["func"]
    name = rec.get("file_name", "name")
    idx = rec.get("idx", 0)

    target = int(rec.get("target", 0))

    safe_proj = name.replace("/", "_")
    base = f"{safe_proj}_{idx}"

    result = analyse(code, name,name,name)
    vuln_flag = 1 if result.get("final_vulnerability_reported") else 0

    # Classify the prediction and save the sample result.
    if vuln_flag == target:
        subfolder = "correct"
        status = "Correct prediction"
    elif vuln_flag == 1 and target == 0:
        subfolder = "false_positives"
        status = "False positive"
    else:
        subfolder = "false_negatives"
        status = "False negative"

    out_dir = os.path.join(result_dir, subfolder)
    os.makedirs(out_dir, exist_ok=True)
    out_json_path = os.path.join(out_dir, f"{base}_full.json")
    with open(out_json_path, "w", encoding="utf-8") as out_json:
        json.dump(result, out_json, indent=2, ensure_ascii=False)

    return idx, vuln_flag, target, status


def main():
    if not os.path.exists(JSONL_PATH):
        logger.error("File not found: %s", JSONL_PATH)
        return

    pred, gt = {}, {}

    # Create the output directories.
    os.makedirs(RESULT_DIR, exist_ok=True)
    for sub in ("correct", "false_positives", "false_negatives"):
        os.makedirs(os.path.join(RESULT_DIR, sub), exist_ok=True)

    logger.info("Starting batch processing (file=%s, batch size=%d, workers=%d)", JSONL_PATH, BATCH_SIZE, MAX_WORKERS)

    # Read one batch at a time.
    with open(OUT_PATH, "a", encoding="utf-8") as out_fp:
        for batch_id, batch in enumerate(chunked(load_jsonl_stream(JSONL_PATH), BATCH_SIZE), 1):
            logger.info("Processing batch %d (%d samples)", batch_id, len(batch))

            # Process samples concurrently within this batch.
            futures = []
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                for rec in batch:
                    futures.append(pool.submit(process_one, rec, RESULT_DIR, OUT_PATH))

                # Collect results in completion order.
                for fut in as_completed(futures):
                    try:
                        idx, vuln_flag, target, status = fut.result()
                    except Exception:
                        # Log individual failures and continue with the remaining samples.
                        logger.error("Failed to process a sample.\n%s", traceback.format_exc())
                        continue

                    pred[idx] = vuln_flag
                    gt[idx] = target

                    # Only the main thread writes to the shared results file.
                    out_fp.write(f"{idx}\t{vuln_flag}\n")
                    out_fp.flush()

                    # Update the running metrics.
                    metrics = compute_metrics(pred, gt)
                    logger.info(
                        f"Idx {idx}: Pred={vuln_flag} / True={target} -> {status}  "
                        f"Precision={metrics['Precision']:.3f}  "
                        f"Recall={metrics['Recall']:.3f}  "
                        f"F1={metrics['F1']:.3f}  "
                        f"Acc={metrics['Accuracy']:.3f}  "
                        f"FPR={metrics['False Positive Rate']:.3f}  "
                        f"FNR={metrics['False Negative Rate']:.3f}"
                    )

            logger.info("Batch %d completed", batch_id)

    # Report the final metrics.
    logger.info("Processing complete. Final metrics:")
    final_metrics = compute_metrics(pred, gt)
    for k, v in final_metrics.items():
        logger.info(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    logger.info("VulAgent started")
    main()
