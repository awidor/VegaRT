import unittest

from compare_nano_inference import check_graph_path, schedule


class InferenceTrials(unittest.TestCase):
    def test_reverse_equal_work_and_preserve_threshold(self):
        for suite in ("pipeline", "auto", "scheduler", "short", "graphs", "graphs_long"):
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

    def test_sparse_graphs_require_reuse_and_a_clean_control(self):
        direct = dict(nemo_graph_captures=0, nemo_graph_replays=0, nemo_graph_capture_us=0)
        replay = dict(direct, nemo_graph_replays=10)
        first = dict(replay, nemo_graph_captures=2, nemo_graph_capture_us=301)
        check_graph_path(False, direct)
        check_graph_path(True, first)
        check_graph_path(True, replay)
        for enabled, data in ((True, direct), (False, first), (False, replay),
                              (True, dict(replay, nemo_graph_capture_us=1))):
            with self.assertRaises(AssertionError):
                check_graph_path(enabled, data)

    def test_graph_trials_compare_equal_lengths_both_sides_of_sparse_threshold(self):
        cases = {case for case, _, _ in schedule("graphs", 1)}
        self.assertIn((0, 384), cases)
        self.assertIn((2060, 384), cases)
        self.assertTrue(any(0 < n < 2048 < n + k for n, k in cases))
        self.assertTrue(any(n >= 32768 for (n, _), _, _ in schedule("graphs_long", 1)))
