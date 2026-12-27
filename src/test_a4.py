"""A4 checks without downloading pretrained weights."""

import unittest

import cv2
import numpy as np
import torch

from a4 import METHODS, compare, extract, pack, score


class MatcherTests(unittest.TestCase):
    def setUp(self):
        self.points = [
            cv2.KeyPoint(x, y, 3, 90)
            for x, y in [(5, 5), (5, 50), (50, 5), (50, 50), (25, 25)]
        ]
        self.d = np.eye(5, 128, dtype=np.float32)
        self.size = (64, 64)

    def test_metadata(self):
        features = pack(self.points, self.d, (80, 60), "cpu")
        self.assertEqual(features["image_size"].tolist(), [[80, 60]])
        self.assertEqual(features["keypoints"].shape, (1, 5, 2))
        self.assertAlmostEqual(features["oris"][0, 0].item(), np.pi / 2)
        self.assertEqual(features["scales"][0, 0].item(), 3)

    def test_no_descriptors(self):
        empty = extract(np.zeros((64, 64), dtype=np.uint8))
        rows = list(compare(empty, empty, np.eye(3), self.size, None, "cpu"))
        self.assertEqual([r["method"] for r in rows], list(METHODS))
        self.assertTrue(all(r["status"] == "too_few" and not r["ok3"] for r in rows))

    def test_shared_features_and_match_indices(self):
        def reversed_matches(inputs):
            self.assertTrue(
                torch.equal(
                    inputs["image0"]["descriptors"],
                    inputs["image1"]["descriptors"].flip(1),
                )
            )
            return {"matches": [torch.tensor([[i, 4 - i] for i in range(5)])]}

        rows = list(
            compare(
                (self.points, self.d),
                (self.points[::-1], self.d[::-1].copy()),
                np.eye(3),
                self.size,
                reversed_matches,
                "cpu",
            )
        )
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(row["inliers"], 5)
            self.assertLess(row["corner_px"], 1e-6)

    def test_inliers_can_miss_geometric_threshold(self):
        matches = [cv2.DMatch(i, i, 0.0) for i in range(5)]
        warp = np.eye(3)
        warp[0, 2] = 4
        r = score(self.points, self.points, matches, warp, self.size)
        self.assertEqual(r["inliers"], 5)
        self.assertEqual((r["ok3"], r["ok5"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
