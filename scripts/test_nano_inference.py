import unittest

from compare_nano_inference import schedule


class InferenceTrials(unittest.TestCase):
    def test_reverse_equal_work_and_preserve_threshold(self):
        for suite in ("pipeline", "auto", "scheduler", "short", "graphs"):
            cases = {}
            for case, iteration, profile in schedule(suite, 2):
                self.assertEqual(profile["target_only_at"], 4)
                self.assertTrue(profile["adaptive_mtp"] and profile["timings"])
                cases.setdefault(case, [[], []])[iteration].append(profile)
            self.assertTrue(cases)
            for forward, reverse in cases.values():
                self.assertEqual(forward, list(reversed(reverse)))
                self.assertGreaterEqual(len(forward), 2)

    def test_pipeline_only_changes_verification(self):
        seen = set()
        for case, _, profile in schedule("pipeline", 1):
            seen.add((case[0], profile["batch_mode"]))
            self.assertFalse(profile.get("mixed"))
        self.assertEqual(seen, {(2, 1), (2, 2), (3, 1), (3, 2)})

    def test_arrivals_and_four_decoders(self):
        mixed = {case for case, _, p in schedule("scheduler", 1) if p.get("mixed")}
        self.assertIn((4, 80), mixed)
        self.assertGreaterEqual(len({delay for n, delay in mixed if n == 3}), 3)

    def test_auto_compares_against_overlap_with_unchanged_prefill(self):
        trials = list(schedule("auto", 2))
        self.assertEqual({p["batch_mode"] for _, _, p in trials}, {2, 3})
        self.assertTrue(all(not p["short_prefill_first"] for _, _, p in trials))
