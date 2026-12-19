import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from compare_nano_defaults import (
    DEFAULTS, Reference, check_defaults, check_server, digest, request, signature, summarize,
)


def reply(**kwargs):
    s = dict(content="hello", reasoning="analysis", finish_reason="stop",
             usage=dict(prompt_tokens=10, completion_tokens=21), tool_calls=[],
             chunk_kinds=["c", "c"], chunk_times=[10.1, 10.3], chunk_gaps_ms=[200],
             t_start=10, decode_ms=200, total_ms=300, ttft_ms=100)
    s.update(kwargs)
    return s


class DefaultTrials(unittest.TestCase):
    def test_only_pair_rng(self):
        body = request("nano", "hello", 32, 75)
        self.assertEqual(body["seed"], 75)
        check_defaults(body)
        for key in (*DEFAULTS, "sampling_profile", "allowed_token_ids", "logit_bias", "ignore_eos"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_defaults(dict(body, **{key: 1}))

    def test_wrong_profile_never_runs(self):
        with patch("compare_nano_defaults.http_json", return_value=(
                dict(default_generation_settings=dict(params=dict(DEFAULTS, top_k=20))), 0)):
            with self.assertRaisesRegex(AssertionError, "sampling defaults"):
                check_server("http://127.0.0.1:1")

    def test_parity_compares_reasoning_arguments_and_probabilities(self):
        tool = dict(id="a", function=dict(name="run_tests", arguments="{}"))
        baseline = digest(signature(reply(tool_calls=[tool])))
        self.assertEqual(baseline, digest(signature(reply(tool_calls=[dict(tool, id="b")]))))
        for change in (dict(reasoning="different"), dict(logprobs=[1]), dict(content="other"),
                       dict(finish_reason="length"), dict(usage=dict(prompt_tokens=10, completion_tokens=20)),
                       dict(tool_calls=[dict(tool, function=dict(name="run_tests", arguments="[]"))])):
            with self.subTest(change=change):
                self.assertNotEqual(baseline, digest(signature(dict(reply(tool_calls=[tool]), **change))))

    def test_incomplete_or_inconsistent_reference_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "ref.jsonl"
            a = dict(case="agent", parity=True, digest="first", request_digest="same")
            p.write_text(json.dumps(a) + "\n")
            reference = Reference(p)
            self.assertTrue(reference.matches("agent", "first"))
            self.assertFalse(reference.matches("agent", "other"))
            reference.check_input("agent", "same")
            with self.assertRaisesRegex(ValueError, "request changed"):
                reference.check_input("agent", "changed")
            with self.assertRaises(ValueError):
                reference.matches("absent", "first")
            with p.open("a") as f:
                print(json.dumps(dict(a, digest="other")), file=f)
            with self.assertRaises(ValueError):
                Reference(p)

    def test_buffered_tool_call_excluded_from_stream_rate(self):
        buffered = reply(tool_calls=[{}], chunk_kinds=["t", "t"], decode_ms=1, total_ms=101)
        stats = summarize([buffered, reply()])
        self.assertEqual(stats["timed_tokens"], 20)
        self.assertEqual(stats["decode_tok_s"], 100)
        self.assertEqual(stats["itl_ms"], 10)
        self.assertEqual(stats["wall_ms"], 300)
        self.assertEqual(stats["batch_tok_s"], 140)
        self.assertNotIn("decode_tok_s", summarize([buffered]))
