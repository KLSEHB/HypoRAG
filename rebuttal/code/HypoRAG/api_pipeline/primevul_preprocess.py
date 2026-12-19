"""Convert the official PrimeVul-v0.1 paired splits to HypoRAG records.

Pair position is retained as ``idx`` for compatibility with the original
HypoRAG exclusion manifest. The two official function IDs are retained too.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


OFFICIAL = {
    "train": (3789, "1b2853c09ac10b5b60d8e995cbf4461b65414dcf90e0cc5086b788caeae1aaaa"),
    "valid": (480, "14516b7168e8d158e1e9fbeb163b655dd704eafd82c734e86cddc84c564b4285"),
    "test": (435, "384758c25142b640f1768bb0d334c43f315c580022ae94973c66e77128fb3821"),
}
EXPECTED_EXCLUSIONS = {"train": 24, "valid": 0, "test": 2}
METADATA = ("project", "commit_id", "file_name", "cwe", "cve", "cve_desc")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def frozen_write(path: Path, content: bytes) -> str:
    """Write once; a changed source requires a fresh output directory."""
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Preprocessed output differs: {path}; choose a new directory")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(content)
    return sha256(content)


def read_exclusions(path: Path) -> dict[str, dict[tuple[int, int], str]]:
    result: dict[str, dict[tuple[int, int], str]] = {split: {} for split in OFFICIAL}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"split", "vuln_idx", "safe_idx", "exclusion_reason"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Invalid exclusion CSV columns: {path}")
        for row in reader:
            split = row["split"].strip()
            if split not in result:
                raise ValueError(f"Unknown exclusion split: {split}")
            key = (int(row["vuln_idx"]), int(row["safe_idx"]))
            reason = row["exclusion_reason"].strip()
            if not reason or key in result[split]:
                raise ValueError(f"Blank or duplicate exclusion: {split} {key}")
            result[split][key] = reason
    return result


def convert_split(source: Path, split: str, exclusions: dict[tuple[int, int], str],
                  *, verify_official: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw = source.read_bytes()
    source_hash = sha256(raw)
    expected_count, expected_hash = OFFICIAL[split]
    if verify_official and source_hash != expected_hash:
        raise ValueError(f"{source} does not match the pinned PrimeVul-v0.1 {split} file")
    lines = [line for line in raw.splitlines() if line.strip()]
    if len(lines) % 2:
        raise ValueError(f"{source} has an odd number of function rows")
    if verify_official and len(lines) != 2 * expected_count:
        raise ValueError(f"{source} has {len(lines)} rows; expected {2 * expected_count}")
    records: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    used_exclusions: set[tuple[int, int]] = set()
    seen_vulnerable_ids: set[int] = set()
    for position in range(0, len(lines), 2):
        left, right = (json.loads(line) for line in lines[position:position + 2])
        pair_position = position // 2
        if (left.get("target"), right.get("target")) != (1, 0):
            raise ValueError(f"{split} pair {pair_position} is not vulnerable/fixed")
        if not all(isinstance(row.get("func"), str) and row["func"].strip() for row in (left, right)):
            raise ValueError(f"{split} pair {pair_position} has an empty function")
        vuln_id, safe_id = int(left["idx"]), int(right["idx"])
        if vuln_id in seen_vulnerable_ids:
            raise ValueError(f"{split} repeats vulnerable function ID {vuln_id}")
        seen_vulnerable_ids.add(vuln_id)
        key = (vuln_id, safe_id)
        mismatched = [field for field in ("project", "commit_id") if left.get(field) != right.get(field)]
        if mismatched and key not in exclusions:
            raise ValueError(f"{split} pair {key} has mismatched metadata but is absent from the exclusion CSV")
        if key in exclusions:
            used_exclusions.add(key)
            excluded.append({"idx": pair_position, "source_vuln_idx": vuln_id,
                             "source_safe_idx": safe_id, "reason": exclusions[key],
                             "mismatched_fields": mismatched})
            continue
        record = {"idx": pair_position, **{field: left.get(field) for field in METADATA},
                  "source_vuln_idx": vuln_id, "source_safe_idx": safe_id,
                  "func_vuln": left["func"], "func_safe": right["func"]}
        records.append(record)
    if used_exclusions != set(exclusions):
        raise ValueError(f"{split} exclusion CSV refers to absent pairs: {sorted(set(exclusions) - used_exclusions)}")
    if verify_official and len(excluded) != EXPECTED_EXCLUSIONS[split]:
        raise ValueError(f"{split} has {len(excluded)} mismatched pairs; expected {EXPECTED_EXCLUSIONS[split]}")
    return records, {"source": str(source.resolve()), "source_sha256": source_hash,
                     "source_pairs": len(lines) // 2, "retained_pairs": len(records), "excluded": excluded}


def prepare(source_dir: Path, output_dir: Path, exclusion_csv: Path,
            *, verify_official: bool = True) -> dict[str, Any]:
    # Validate every split before writing any output.
    exclusions = read_exclusions(exclusion_csv)
    converted = {
        split: convert_split(source_dir / f"primevul_{split}_paired.jsonl", split, exclusions[split],
                             verify_official=verify_official)
        for split in OFFICIAL
    }
    manifest: dict[str, Any] = {"dataset": "PrimeVul-v0.1 paired", "official_hashes_checked": verify_official,
                                "exclusion_csv": str(exclusion_csv.resolve()),
                                "exclusion_csv_sha256": sha256(exclusion_csv.read_bytes()),
                                "splits": {}}
    for split, (records, summary) in converted.items():
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode("utf-8")
        summary["merged_sha256"] = frozen_write(output_dir / f"primevul_{split}_merged.jsonl", content)
        manifest["splits"][split] = summary
    frozen_write(output_dir / "preprocess_manifest.json",
                 (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path, help="directory with the three official *_paired.jsonl files")
    parser.add_argument("output_dir", type=Path, help="new directory for merged splits and audit manifest")
    parser.add_argument("--excluded-samples-csv", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_dir, args.output_dir, args.excluded_samples_csv), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
