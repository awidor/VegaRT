import unittest
from unittest.mock import patch

from compare_nano_vision import image_result, schedule
from compare_nano_q8 import order


class VisionTrials(unittest.TestCase):
    def test_equal_variants_and_reversed_rounds(self):
        self.assertEqual(list(order({"ref": 0, "test": 1}, 2)),
                         [(0, "ref"), (0, "test"), (1, "test"), (1, "ref")])
        self.assertEqual(schedule("large"), [(1540, 1540, False)])
        self.assertIn((1280, 720, True), schedule("concurrent"))
        self.assertIn((1280, 720, False), schedule("image"))

    def test_usage_and_full_signature(self):
        answer = {"message": {"content": "Red."}, "finish_reason": "stop",
                  "logprobs": {"content": [{"top_logprobs": list(range(5))}]}}
        usage = {"prompt_tokens": 1253, "completion_tokens": 2,
                 "prompt_tokens_details": {"cached_tokens": 1248}}
        with patch("compare_nano_vision.http_json", return_value=(
                dict(choices=[answer], usage=usage), 111)):
            key, elapsed, cached = image_result("url", {}, "red")
            self.assertEqual((elapsed, cached), (111, 1248))
            self.assertEqual(key, ("Red.", "stop", answer["logprobs"]["content"], 2, 1253))
            with self.assertRaises(AssertionError):
                image_result("url", {}, "blue")
            answer["logprobs"]["content"][0]["top_logprobs"].pop()
            with self.assertRaises(AssertionError):
                image_result("url", {}, "red")
