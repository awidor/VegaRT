"""Exercise Nano trial checks without loading weights or contacting a server."""

import unittest

from compare_nano_load import BASE, check_policy, check_streams, digest, policies, workloads


def example(text, t, last):
    return dict(content=text, reasoning="", tool_calls=[], finish_reason="length",
                usage=dict(prompt_tokens=5, completion_tokens=8), t_first=t,
                chunk_times=[t, last])


class NanoTrials(unittest.TestCase):
    def test_paired_directions_and_adaptive_thresholds(self):
        for n in range(1, 9):
            (i, ref), (j, alt), (k, alt2), (m, ref2) = policies(n, 2)
            self.assertEqual((i, j, k, m), (0, 0, 1, 1))
            self.assertEqual(ref, BASE)
            self.assertEqual((ref, alt), (ref2, alt2))
            self.assertEqual(alt["target_only_at"], 2 if n in (2, 3) else 0)
            self.assertEqual("mtp" in alt, n == 1)
            self.assertEqual(alt.get("mtp", 0), 0)

    def test_fixed_target_only_and_disabled_threshold_are_distinct(self):
        off = dict(nano_target_only_steps=0, drafted_tokens=0)
        on = dict(nano_target_only_steps=0, drafted_tokens=25)
        solo = list(policies(1, 1))[1][1]
        multi = list(policies(8, 1))[1][1]
        check_policy(solo, 1, off)
        check_policy(multi, 8, on)
        check_policy(BASE, 8, dict(off, nano_target_only_steps=3))
        with self.assertRaises(AssertionError):
            check_policy(solo, 1, on)
        with self.assertRaises(AssertionError):
            check_policy(multi, 8, off)
        with self.assertRaises(AssertionError):
            check_policy(BASE, 4, off)

    def test_workloads_are_distinct_and_seeded(self):
        reqs = workloads("model", 8, "blend", 32, 739)
        self.assertEqual(len({r["messages"][0]["content"] for r in reqs}), 8)
        self.assertEqual([r.get("seed") for r in reqs[::2]], [739, 741, 743, 745])
        self.assertTrue(all(r["temperature"] == 0 for r in reqs[1::2]))
        self.assertFalse(any(r["enable_thinking"] for r in reqs))

    def test_predictable_control_preserves_sampling(self):
        reqs = workloads("model", 3, "count_seeded", 48, 851)
        self.assertEqual([r["seed"] for r in reqs], [851, 852, 853])
        for low, request in zip((10, 30, 50), reqs):
            self.assertIn(f"Start at {low},", request["messages"][0]["content"])
        self.assertTrue(all(r["temperature"] == 0 for r in workloads("m", 2, "count", 48, 851)))

    def test_digest_ignores_timing_but_detects_slot_order(self):
        first, second = example("one", 1, 3), example("two", 2, 4)
        outputs, ms = check_streams([first, second], 8)
        self.assertEqual(ms, 1000)
        changed = dict(first, t_first=1.5)
        self.assertEqual(digest(outputs), digest(check_streams([changed, second], 8)[0]))
        self.assertNotEqual(digest(outputs), digest(check_streams([second, first], 8)[0]))

    def test_reject_incomplete_nonconcurrent_or_warm_results(self):
        first = example("one", 1, 3)
        second = example("two", 2, 4)
        for other in (first, dict(second, t_first=3), dict(second, finish_reason="stop"),
                      dict(second, usage=dict(second["usage"], prompt_tokens_details={"cached_tokens": 1})),
                      dict(second, reasoning="unexpected")):
            with self.assertRaises(AssertionError):
                check_streams([first, other], 8)


if __name__ == "__main__":
    unittest.main()
