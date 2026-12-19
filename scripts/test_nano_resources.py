import unittest

from unittest.mock import patch

from compare_nano_resources import measure, raw_request, schedule


class ResourceTrials(unittest.TestCase):
    def test_reverse_every_case(self):
        for suite in ("control", "cache", "dialogue", "warmchat", "raw", "arrival", "late", "burst", "link", "tools"):
            pairs = {}
            for name, iteration, label, profile in schedule(suite, 2):
                pairs.setdefault(name, [[], []])[iteration].append((label, profile))
                self.assertEqual((profile["decoding"], profile["steps"]), (128, 2))
                self.assertEqual(profile["target_only_at"], 4)
                self.assertTrue(profile["short_prefill_first"] and profile["timings"])
            self.assertTrue(pairs)
            for forward, reverse in pairs.values():
                self.assertEqual(forward, list(reversed(reverse)))

    def test_each_arm_changes_one_factor(self):
        for suite in ("control", "cache", "dialogue", "warmchat", "raw", "arrival", "late", "burst", "link", "tools"):
            first = {}
            for name, _, label, profile in schedule(suite, 1):
                baseline = first.setdefault(name, profile)
                if baseline is profile:
                    self.assertFalse(profile["async_link"] or profile["yield_prefill"]
                                     or profile["short_us_per_mib"])
                    continue
                changed = [key for key in baseline if baseline[key] != profile[key]]
                expected = ("async_link" if suite in ("link", "tools") else
                            "short_us_per_mib" if suite in ("cache", "dialogue", "warmchat", "raw") else
                            "yield_prefill" if label == "yield" else "idle")
                self.assertEqual(changed, [expected])

    def test_burst_and_admission_ranges(self):
        self.assertEqual({name for name, *_ in schedule("burst", 1)}, {"burst-3", "burst-7"})
        self.assertEqual({p["short_us_per_mib"] for *_, p in schedule("cache", 1)},
                         {0, 2000, 4000, 8000})

    def test_limit_is_independent_of_cost_threshold(self):
        for suite in ("raw", "cache", "dialogue", "warmchat"):
            trials = list(schedule(suite, 2, capped=True))
            self.assertEqual([p["short_us_per_mib"] for *_, p in trials], [0, 8000, 8000, 0])
            self.assertEqual([p.get("short_max_tokens") for *_, p in trials], [None, 63, 63, None])

    def test_selective_link_keeps_reference_direct(self):
        for combined in (True, False):
            for _, _, label, p in schedule("link", 2, link_min_rows=64, combined=combined):
                if label == "direct":
                    self.assertFalse(p["async_link"] or p["yield_prefill"])
                    self.assertNotIn("link_min_rows", p)
                else:
                    self.assertEqual(p["link_min_rows"], 64)
                    self.assertTrue(p["async_link"])
                    self.assertEqual(p["yield_prefill"], combined)
                    self.assertEqual(p.get("short_max_tokens"), 63 if combined else None)

    def test_raw_twins_have_independent_suffixes(self):
        def answer(url, path, payload, timeout):
            n = len(payload["prompt"])
            self.assertEqual(path, "/v1/completions")
            return dict(choices=[dict(logprobs={"token_logprobs": [0.]})],
                        usage=dict(prompt_tokens=n, prompt_tokens_details=dict(cached_tokens=0))), 1

        with patch("compare_nano_resources.http_json", side_effect=answer) as send:
            for phase in ("cold", "memory", "restart"):
                raw_request("url", "model", 4, phase)
            a, b, c = [call.args[2]["prompt"] for call in send.call_args_list]
            self.assertEqual(len(a), 64)
            self.assertEqual(a, b[:64])
            self.assertEqual(a, c[:64])
            self.assertNotEqual(b[64:], c[64:])

    def test_overlap_can_run_entirely_below_transfer_threshold(self):
        profile = dict(async_link=True, link_min_rows=64)
        with patch("compare_nano_resources.overlap_trial", return_value=([], {})), \
             patch("compare_nano_resources.check_cache", return_value={}), \
             patch("compare_nano_resources.report", return_value=dict(buffered=0, stage_link_transfers=122)):
            _, result = measure("url", {}, "overlap", profile)
            self.assertEqual(result["buffered"], 0)
            with self.assertRaises(AssertionError):
                measure("url", {}, "overlap", dict(profile, link_min_rows=1))
