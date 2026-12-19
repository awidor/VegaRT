import unittest
from unittest.mock import patch

from compare_nano_q8 import cases, measure, order, request_count, stream_stats
from nano_q8_trace import summarize


class Q8Trials(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(list(order({"a": 0, "b": 1}, 2)), [(0, "a"), (0, "b"), (1, "b"), (1, "a")])
        fixed = dict(cases(["fixed"]))
        self.assertEqual([x["mtp"] for x in fixed.values()], [2, 1, 2, 3, 0])
        self.assertNotIn("tools", fixed)
        mixed = dict(cases(["mixed"]))
        self.assertEqual([request_count(k) for k in mixed], [2, 4, 5, 6, 7, 8, 9])
        self.assertTrue(all("mtp" not in p and p["target_only_at"] == 4 for p in mixed.values()))

    def test_match_historical_prompt_and_length(self):
        with patch("compare_nano_q8.graph_trial") as trial:
            trial.return_value = ("ok", dict(prompt=2341, ttft_ms=2000, decode_ms=500))
            _, data = measure("prefill", "url", {}, {})
            trial.assert_called_once_with("url", {}, 2304, 72)
            self.assertEqual(data["decode_tok_s"], 142)
            with self.assertRaises(AssertionError):
                measure("depth-0", "url", {}, {})

    def test_cached_and_single_token(self):
        result = stream_stats(dict(usage=dict(prompt_tokens=20000, completion_tokens=1,
                                              prompt_tokens_details=dict(cached_tokens=19000)),
                                   ttft_ms=500, decode_ms=1, chunk_gaps_ms=[], chunk_times=[], tool_calls=[]))
        self.assertEqual(result["prefill_tok_s"], 2000)
        self.assertIsNone(result["itl_ms"])
        self.assertIsNone(result["longest_chunk_gap_ms"])

    def test_buffered_tool_call_excluded_from_decode_rate(self):
        result = stream_stats(dict(usage=dict(prompt_tokens=17000, completion_tokens=90),
                                   ttft_ms=500, decode_ms=1, chunk_gaps_ms=[1], chunk_times=[0, .001],
                                   chunk_kinds=["t", "t"], tool_calls=[{}]))
        self.assertIsNone(result["decode_tok_s"])

    def test_trace_counts_and_rates(self):
        draft = ["Q8_OP 1 1 1 3072 4096 1 2 8"] * 7
        forward = ["Q8_OP 0 0 128 3072 18432 4 5 45"] * 106
        rows = list(summarize(draft + forward + ["Q8_STEP 0 0 128 106 10600", "Q8_STEP 1 1 1 7 100"]))
        self.assertEqual([r["share_pct"] for r in rows], [50, 70])
        self.assertEqual(rows[1]["shapes"][0]["weight_GB_s"], 1671.168)
        self.assertAlmostEqual(rows[0]["shapes"][0]["dot_TOP_s"], 2 * 128 * 3072 * 18432 / 45e6)
        for lines in ([], draft, draft[1:] + ["Q8_STEP 1 1 1 7 100"], ["Q8_OP 0 0 1 1 1 1 1 nan"]):
            with self.assertRaises(ValueError):
                list(summarize(lines))
