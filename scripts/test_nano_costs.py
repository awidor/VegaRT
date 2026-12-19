import unittest

from compare_nano_costs import PROFILE, after_count, arms, integral


class NanoCostTrials(unittest.TestCase):
    def test_energy_integrates_only_workload_interval(self):
        self.assertAlmostEqual(integral([0, 1, 2], [0, 100, 200], .5, 1.5), 100)
        self.assertAlmostEqual(integral([0, 1, 2], [100, 100, 100], .1, 1.9), 180)
        self.assertIsNone(integral([0, 1], [100, 100], .5, 1.5))
        self.assertIsNone(integral([1], [100], 1, 1))

    def test_mixed_workload_includes_warm_repeat(self):
        self.assertEqual(after_count('mixed'), 6)
        self.assertEqual(after_count('warm'), 2)
        self.assertEqual(after_count('schema-dense'), 2)
        self.assertEqual(after_count('dense-8'), 8)
        self.assertEqual(after_count('code-16384'), 1)
        self.assertEqual(after_count('blend-long-3'), 3)
        self.assertEqual(after_count('transition'), 6)
        self.assertEqual(after_count('stagger-3'), 3)
        self.assertEqual(after_count('vision-decode'), 4)
        self.assertEqual(after_count('warm-decode'), 2)

    def test_sampling_control_disables_grammar_with_greedy(self):
        active, dense = (dict(PROFILE, **flags) for _, flags in arms('sampling'))
        self.assertTrue(active['gpu_greedy'] and active['gpu_grammar'] and active['gpu_sampling'])
        self.assertFalse(dense['gpu_greedy'] or dense['gpu_grammar'] or dense['gpu_sampling'])
        self.assertEqual(dense['target_only_at'], active['target_only_at'])
        self.assertEqual(dense['link_min_rows'], active['link_min_rows'])

    def test_mtp_startup_arms_isolate_initial_and_high_acceptance_changes(self):
        flags = dict(arms('mtp_startup'))
        self.assertEqual(flags['old']['cost_startup_tokens'], 0)
        self.assertEqual(flags['old']['cost_high_probe_period'], 16)
        self.assertEqual(flags['startup']['cost_startup_tokens'], 8)
        self.assertEqual(flags['startup']['cost_high_probe_period'], 16)
        self.assertEqual(flags['protected']['cost_startup_tokens'], 0)
        self.assertEqual(flags['protected']['cost_high_probe_period'], 64)
        self.assertEqual(flags['combined']['cost_startup_tokens'], 8)
        self.assertEqual(flags['combined']['cost_high_probe_period'], 64)
        immediate = dict(arms('mtp_first_decode'))
        self.assertTrue(immediate['legacy_immediate']['first_decode_immediate'])
        self.assertFalse(immediate['legacy_immediate']['cost_mtp'])
        self.assertFalse(immediate['combined']['first_decode_immediate'])
        self.assertTrue(immediate['immediate']['first_decode_immediate'])

    def test_mtp_and_graph_arms_preserve_capacity_controls(self):
        for suite in ('mtp', 'load_mtp', 'graphs', 'balance', 'link', 'cost_mtp', 'cost_load', 'mtp_startup', 'mtp_startup_energy', 'mtp_first_decode'):
            for _, flags in arms(suite):
                profile = dict(PROFILE, **flags)
                self.assertEqual((profile['idle'], profile['decoding'], profile['steps']), (2048, 128, 2))
                self.assertTrue(profile['timings'] and profile['tiled_vision'] and profile['parallel_vision'])


if __name__ == '__main__':
    unittest.main()
