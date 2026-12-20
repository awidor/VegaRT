import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import compare_nano_costs
from compare_nano_costs import (PROFILE, after_count, alternating_bound, arms, check_stable_trial, integral,
                                stage_window, stream_gap_stats)
from nano_hardware import check_power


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
        self.assertEqual(after_count('stages-8'), 8)
        self.assertEqual(after_count('vision-hd'), 4)
        self.assertEqual(after_count('arrival'), 2)
        self.assertEqual(after_count('decision'), 2)

    def test_power_limit_is_checked_for_each_board(self):
        cards = [dict(gpu=0, pci='0000:01:00.0'), dict(gpu=1, pci='0000:02:00.0')]
        with tempfile.TemporaryDirectory() as name:
            files = []
            for card in cards:
                path = Path(name) / card['pci'] / 'hwmon/hwmon0/power1_cap'
                path.parent.mkdir(parents=True)
                path.write_text('160000000\n')
                files.append(path)
            check_power(cards, 160, Path(name))
            with self.assertRaisesRegex(AssertionError, 'expected 180 W on GPU 0, got 160 W'):
                check_power(cards, 180, Path(name))
            files[1].write_text('180000000\n')
            with self.assertRaisesRegex(AssertionError, 'on GPU 1, got 180 W'):
                check_power(cards, 160, Path(name))
            self.assertEqual([p.read_text() for p in files], ['160000000\n', '180000000\n'])

    def test_stage_window_requires_constant_target_rows(self):
        def snapshot(sweeps, tokens, count, total, **changes):
            return dict(backend=dict(dict(
                decode_sweeps=sweeps, decode_tokens_total=tokens, draft_passes=0, prefill_sweeps=3,
                nemo_timings=[dict(decode=dict(count=count, sum_ms=total * k), skipped=0) for k in (1, 2)],
            ), **changes))
        first = snapshot(10, 30, 10, 50)
        window = stage_window(first, snapshot(110, 330, 110, 550), 3)
        self.assertEqual((window['sweeps'], window['s0_ms'], window['s1_ms']), (100, 5, 10))
        for last in (snapshot(110, 329, 110, 550), snapshot(20, 60, 20, 100),
                     snapshot(110, 330, 110, 550, prefill_sweeps=4),
                     snapshot(110, 330, 110, 550, draft_passes=1)):
            with self.assertRaises(AssertionError):
                stage_window(first, last, 3)

    def test_alternating_bound_spans_flat_and_linear_stage_costs(self):
        # Cost independent of rows gains nothing; linear cost doubles throughput.
        flat = alternating_bound({1: (5, 5), 2: (5, 5), 4: (5, 5)})
        self.assertEqual(flat, {2: 1, 4: 1})
        self.assertEqual(alternating_bound({2: (10, 10), 4: (20, 20)}), {4: 2})
        self.assertEqual(alternating_bound({4: (20, 20)}), {})
        self.assertAlmostEqual(alternating_bound({1: (9, 1), 2: (10, 2)})[2], 12 / 18)

    def test_stage_cases_and_suite_cannot_be_mixed(self):
        common = ['x', '--binary', 'b', '--config', 'c', '--probe', 'p']
        for options in (['--suite', 'stages', '--cases', 'warm'], ['--suite', 'engine', '--cases', 'stages-2'],
                        ['--suite', 'stages', '--cases', 'stages-9'],
                        ['--suite', 'engine', '--cases', 'warm', '--power-limit', '0']):
            with patch('sys.argv', common + options), patch.object(compare_nano_costs, 'probe') as probe, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                compare_nano_costs.main()
            probe.assert_not_called()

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

    def test_longest_gap_preserves_stream_position_and_outlier(self):
        single = dict(t_start=0, t_first=.1, ttft_ms=100, total_ms=100, decode_ms=0,
                      chunk_times=[.1], chunk_gaps_ms=[], usage={'completion_tokens': 1}, tool_calls=[])
        longer = dict(single, chunk_times=[.1, .12, .3425], chunk_gaps_ms=[20, 222.5],
                      chunk_kinds=['c'] * 3, total_ms=342.5, decode_ms=242.5,
                      usage={'completion_tokens': 3})
        gaps = stream_gap_stats([single, longer])['longest_stream_gaps']
        self.assertIsNone(gaps[0])
        self.assertEqual((gaps[1]['gap_ms'], gaps[1]['chunk']), (222.5, 2))
        self.assertAlmostEqual(gaps[1]['offset_ms'], 242.5)

    def test_stable_trial_arms_only_toggle_group_time(self):
        a, b = [dict(PROFILE, **flags) for _, flags in arms('mtp_stable_group')]
        self.assertFalse(a.pop('stable_group_time'))
        self.assertTrue(b.pop('stable_group_time'))
        self.assertEqual(a, b)
        self.assertFalse(a['cost_mtp'] or a['energy_mtp'])
        self.assertTrue(a['first_decode_immediate'])
        self.assertEqual(a['target_only_at'], 4)
        self.assertEqual(after_count('replace-2'), 3)

    def test_stable_trial_requires_each_workload_to_exercise_its_policy(self):
        costs = dict(policy_windows=10, by_width={'2': {'policy_windows': 10}})
        check_stable_trial(True, 'blend-long-2', costs, {})
        check_stable_trial(True, 'replace-2', costs, {'policy_windows_at_replacement': 4})
        with self.assertRaises(AssertionError):
            check_stable_trial(True, 'count-long-3', costs, {})
        with self.assertRaises(AssertionError):
            check_stable_trial(True, 'replace-2', costs, {'policy_windows_at_replacement': 10})
        with self.assertRaises(AssertionError):
            check_stable_trial(False, 'blend-long-2', costs, {})
        for width in ('1', '4'):
            with self.assertRaises(AssertionError):
                check_stable_trial(True, 'transition', {'by_width': {width: {'policy_windows': 1}}}, {})

    def test_mtp_and_graph_arms_preserve_capacity_controls(self):
        for suite in ('mtp', 'load_mtp', 'graphs', 'balance', 'link', 'meta', 'prefill', 'cost_mtp', 'cost_load', 'mtp_startup', 'mtp_startup_energy', 'mtp_first_decode'):
            for _, flags in arms(suite):
                profile = dict(PROFILE, **flags)
                self.assertEqual((profile['idle'], profile['decoding'], profile['steps']), (2048, 128, 2))
                self.assertTrue(profile['timings'] and profile['tiled_vision'] and profile['parallel_vision'])


if __name__ == '__main__':
    unittest.main()
