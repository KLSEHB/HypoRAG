import csv
import json
import tempfile
import unittest
from pathlib import Path

from api_pipeline.primevul_preprocess import prepare


def pair(vuln_id, safe_id, *, commit="same", safe_commit=None):
    common = {"project": "p", "commit_id": commit, "file_name": "a.c",
              "cwe": ["CWE-1"], "cve": "CVE-X", "cve_desc": "test"}
    return [
        {**common, "idx": vuln_id, "target": 1, "func": f"void f{vuln_id}(void) {{}}"},
        {**common, "idx": safe_id, "target": 0, "commit_id": safe_commit or commit,
         "func": f"void f{safe_id}(void) {{}}"},
    ]


class PrimeVulPreprocessTests(unittest.TestCase):
    def test_direct_official_shape_and_csv_exclusions(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source, output = base / "source", base / "output"
            source.mkdir()
            for split, rows in {
                "train": pair(100, 200) + pair(101, 201, safe_commit="other") + pair(102, 202),
                "valid": pair(103, 203),
                "test": pair(104, 204) + pair(105, 205, safe_commit="other"),
            }.items():
                (source / f"primevul_{split}_paired.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            exclusions = base / "excluded_samples.csv"
            with exclusions.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["split", "vuln_idx", "safe_idx", "exclusion_reason"])
                writer.writerows([
                    ["train", 101, 201, "Mismatched commit IDs"],
                    ["train", 102, 202, "Excessive length"],
                    ["test", 105, 205, "Mismatched commit IDs"],
                ])
            manifest = prepare(source, output, exclusions, verify_official=False)
            self.assertEqual([manifest["splits"][s]["retained_pairs"] for s in ("train", "valid", "test")],
                             [1, 1, 1])
            train = json.loads((output / "primevul_train_merged.jsonl").read_text(encoding="utf-8"))
            self.assertEqual((train["idx"], train["source_vuln_idx"], train["source_safe_idx"]),
                             (0, 100, 200))
            self.assertNotIn("target", train)
            self.assertEqual(prepare(source, output, exclusions, verify_official=False), manifest)
            exclusions.write_text(exclusions.read_text(encoding="utf-8") +
                                  "train,999,999,Excessive length\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "absent pairs"):
                prepare(source, output, exclusions, verify_official=False)

    def test_mismatch_must_be_listed(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = base / "source"
            source.mkdir()
            for split in ("train", "valid", "test"):
                rows = pair(1, 2, safe_commit="other" if split == "test" else None)
                (source / f"primevul_{split}_paired.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            exclusions = base / "excluded.csv"
            exclusions.write_text("split,vuln_idx,safe_idx,exclusion_reason\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "absent from the exclusion CSV"):
                prepare(source, base / "out", exclusions, verify_official=False)


if __name__ == "__main__":
    unittest.main()
