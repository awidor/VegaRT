"""Regression checks for complete tool calls delivered as a pair of SSE events."""

import unittest
from collections import defaultdict

from verify_and_bench import has_decode_timing, summarize_agentic_turns


def turn(kinds, tokens, ms, calls=1):
    return dict(chunk_times=list(range(len(kinds))), chunk_kinds=list(kinds),
                chunk_gaps_ms=[ms] * (len(kinds) - 1), completion_tokens=tokens,
                decode_ms=ms, tool_calls=calls, ttft_ms=70, prompt_tokens=500,
                cached_tokens=480)


class AgenticTiming(unittest.TestCase):
    def test_only_separable_decode_time_contributes_to_rates(self):
        turns = [turn("tt", 161, .1), turn("rtt", 11, 200)]
        stats = summarize_agentic_turns(turns, defaultdict(float), "a")
        self.assertEqual(stats["a_completion_tokens"], 172)
        self.assertEqual(stats["a_timed_turns"], 1)
        self.assertEqual(stats["a_timed_decode_tokens"], 10)
        self.assertEqual(stats["a_decode_tok_s"], 50)
        self.assertEqual(stats["a_itl_ms_per_token"], 20)
        self.assertAlmostEqual(stats["a_ttft_s_total"], .14)

    def test_all_buffered_preserves_usage_without_a_rate(self):
        turns = [turn("tttt", 200, .15, calls=2), turn("c", 1, .2)]
        stats = summarize_agentic_turns(turns, defaultdict(float), "a")
        self.assertEqual(stats["a_completion_tokens"], 201)
        self.assertEqual(stats["a_timed_turns"], 0)
        self.assertNotIn("a_decode_tok_s", stats)
        self.assertNotIn("a_itl_ms_per_token", stats)

    def test_incremental_tool_and_text_streams(self):
        self.assertTrue(has_decode_timing(turn("ttt", 3, 50)))
        self.assertTrue(has_decode_timing(turn("cc", 2, 20, calls=0)))
        self.assertFalse(has_decode_timing(turn("cc", 2, 0, calls=0)))
        self.assertFalse(has_decode_timing(turn("c", 70, .1, calls=0)))


if __name__ == "__main__":
    unittest.main()
