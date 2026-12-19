import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from api_pipeline import run_formal_hyporag as formal
from api_pipeline import run_thinking_joint_hypothesis_generation as standalone
from api_pipeline.blind_input import blind_messages, checked_rows


class BlindInputTests(unittest.TestCase):
    code = 'text = "safe, vuln, idx, side, naïve"\n'

    def test_formal_messages_at_mock_transport(self):
        # Identical text under opposite labels and different IDs must be indistinguishable.
        records = [dict(idx=i, func_vuln=self.code, func_safe=self.code,
                        target=1, project="PRIVATE", cve="PRIVATE") for i in (81, 204)]
        for entry, source, stage in (
            (formal.generate_s0, "selected_test", "s0"),
            (formal.generate_train_s0, "selected_train", "train_s0"),
        ):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                args = SimpleNamespace(output_dir=Path(tmp), pilot_count=4, workers=1,
                    s0_prompt_version="test", model_name="mock", temperature=0, top_p=1,
                    chat_template_family="mock", api_base="", api_key="", retries=2,
                    timeout=1, reasoning_effort="medium", resume_failed=False)
                with (
                    patch.object(formal, source, return_value=records),
                    patch.object(formal, "taxonomy_definition", return_value={"families": []}),
                    patch.object(formal, "joint_system", return_value="fixed"),
                    patch.object(formal, "PromptBudgeter") as budget,
                    patch.object(formal, "build_client"),
                    patch.object(formal, "validate_hypotheses", return_value={}),
                    patch.object(formal.time, "sleep"),
                    patch.object(formal, "call_chat_completion_with_usage") as transport,
                ):
                    budget.return_value.completion_budget.return_value = (1, 5)
                    budget.return_value.input_tokens.return_value = 1
                    transport.side_effect = [ValueError("PRIVATE"), ("{}", {})] * 4
                    entry(args)
                    self.assertEqual(transport.call_count, 8)
                    expected = blind_messages("fixed", self.code)
                    self.assertEqual(json.loads(expected[1]["content"]), {"function": self.code})
                    for i, call in enumerate(transport.call_args_list):
                        messages = call.kwargs["messages"]
                        self.assertEqual(messages[:2], expected)
                        self.assertEqual(len(messages), 2 + i % 2)
                        self.assertEqual(messages, transport.call_args_list[i % 2].kwargs["messages"])
                    rows = checked_rows(formal.read_jsonl(Path(tmp) / "pilots" / (stage + ".jsonl")))
                    self.assertEqual(len({r["key"] for r in rows}), 4)
                    self.assertEqual(len({r["input_hash"] for r in rows}), 1)
                    entry(args)
                    self.assertEqual(transport.call_count, 8)

    def test_standalone_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(output_dir=Path(tmp), source_dir=Path(tmp), taxonomy="",
                analysis_profile="", prompt_version="", limit=0, api_key_env="UNUSED")
            records = {123: {"func_vuln": "example", "side": "vuln"}}
            with (
                patch.object(standalone, "selected_records", return_value=([123], records, 100)),
                patch.object(standalone, "taxonomy_definition", return_value={"families": []}),
                patch.object(standalone, "joint_system", return_value="fixed"),
                patch.object(standalone, "stable_hash", wraps=standalone.stable_hash) as hashed,
                patch.object(standalone, "load_api_key", side_effect=RuntimeError("offline")),
            ):
                with self.assertRaisesRegex(RuntimeError, "offline"):
                    standalone.generate(args)
                hashed.assert_called_once_with(blind_messages("fixed", "example"))

    def test_reject_legacy_and_malformed_cache(self):
        for extra in [{"idx": 0}, {"side": "safe"}, {"target": 1}, {"project": "X"}]:
            messages = blind_messages("fixed", "example")
            messages[1]["content"] = json.dumps({"function": "example", **extra})
            with self.assertRaisesRegex(ValueError, "legacy"):
                checked_rows([{"messages": messages, "input_hash": formal.stable_hash(messages)}])
        for row in [{}, {"messages": []}, {"messages": blind_messages("fixed", "x"), "input_hash": "wrong"}]:
            with self.assertRaises(ValueError):
                checked_rows([row])

    def test_empty_object_is_empty_hypothesis_list(self):
        for prompt_version in standalone.PROMPT_VERSIONS:
            with self.subTest(prompt_version=prompt_version):
                self.assertEqual(
                    standalone.validate({}, self.code, set(), prompt_version),
                    {"hypotheses": []},
                )
        for malformed in (
            {"hypotheses": None},
            {"unexpected": []},
            {"hypotheses": {}},
            {"hypotheses": [{}]},
        ):
            with self.subTest(malformed=malformed):
                with self.assertRaises(ValueError):
                    standalone.validate(malformed, self.code, set(), "conservative_v1")
