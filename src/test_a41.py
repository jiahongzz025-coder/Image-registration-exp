"""Check paired comparisons and timing using a tiny deterministic matcher."""

import unittest

import cv2
import numpy as np
import torch

from a41 import difference, measure


class Diagnostics(unittest.TestCase):
    def test_equal_counts_can_hide_changed_matches(self):
        result = difference([(1, 1), (2, 2)], [(1, 1), (2, 3)])
        self.assertEqual(
            (result["changed"], result["only_first"], result["only_second"]), (1, 1, 1)
        )

    def test_order_only(self):
        matches = [(1, 1), (2, 2)]
        result = difference(matches, matches[::-1])
        self.assertEqual((result["changed"], result["order_only"]), (0, 1))

    def test_exclude_warmup_and_check_repeats(self):
        calls = []

        def predict(inputs):
            calls.append(len(calls))
            return {"matches": [torch.tensor([[0, calls[-1]]])], "stop": 5}

        feature = (
            [cv2.KeyPoint(i, i, 1) for i in range(4)],
            np.eye(4, 128, dtype=np.float32),
        )
        pairs, _, stop, times, unstable = measure(
            predict, "cpu", feature, feature, (8, 8), 2
        )
        self.assertEqual(len(calls), 3)
        self.assertEqual((pairs, stop, len(times), unstable), ([(0, 1)], 5, 2, True))


if __name__ == "__main__":
    unittest.main()
