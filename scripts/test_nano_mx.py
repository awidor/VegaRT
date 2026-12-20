import unittest

from nano_mx_trace import summarize


class RoutedProjections(unittest.TestCase):
    def test_steps(self):
        for gpu, mode, count in [(0, 0, 15), (1, 0, 13), (1, 1, 1), (1, 2, 1)]:
            header = f"{gpu} {mode} 3"
            pair = [f"MX_OP {header} 768 4096 1 4 25", f"MX_OP {header} 4096 768 1 6 35"]
            lines = pair * count + [f"MX_STEP {header} {2 * count} {count * 100}"]
            sample, = summarize(["other"] + lines * 2)
            self.assertEqual(sample["share_pct"], 70)
            self.assertEqual(sample["down"], 2 * count)
            self.assertEqual(sample["up_pack_us"], 8 * count)
            for broken in ([], lines[:-1], lines[1:], [lines[1]] + lines[1:],
                           [lines[0].replace(" 25", " nan")] + lines[1:]):
                with self.assertRaises(ValueError):
                    list(summarize(broken))

    def test_prompts(self):
        from compare_nano_mx import prompts
        samples = dict(prompts())
        self.assertEqual(samples, dict(prompts()))
        self.assertTrue(samples["repeat"].startswith(" green" * 2304 + "\n"))
        words = samples["varied"].splitlines()[0].split()
        self.assertEqual(len(words), 2304)
        self.assertGreater(len(set(words)), 40)
