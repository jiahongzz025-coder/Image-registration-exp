import unittest
import numpy as np
import cv2
from a3 import errors, transforms, trial


class TestAccuracy(unittest.TestCase):
    def test_correct_inverse(self):
        for name, T in transforms(512, 512):
            with self.subTest(condition=name):
                np.testing.assert_allclose(errors(np.linalg.inv(T), T, 512, 512), 0, atol=1e-8)

    def test_reversed_direction(self):
        T = dict(transforms(512, 512))["shift"]
        np.testing.assert_allclose(errors(T, T, 512, 512), np.hypot(40, 20))

    def test_known_offset(self):
        H = np.float64([[1, 0, 3], [0, 1, 4], [0, 0, 1]])
        np.testing.assert_allclose(errors(H, np.eye(3), 256, 256), 5)

    def test_bad_model(self):
        with self.assertRaises(ValueError):
            errors(np.zeros((3, 3)), np.eye(3), 256, 256)

    def test_blank_image(self):
        blank = np.zeros((128, 128, 3), dtype=np.uint8)
        row = trial(blank, blank, np.eye(3))
        self.assertEqual(row["status"], "too_few")
        self.assertEqual(row["ok3"], 0)
        self.assertIsNone(row["corner_px"])

    def test_real_estimator(self):
        rgb = np.random.default_rng(12).integers(0, 256, (256, 256, 3), dtype=np.uint8)
        T = dict(transforms(256, 256))["shift"]
        row = trial(cv2.warpPerspective(rgb, T, (256, 256)), rgb, T)
        self.assertEqual(row["ok1"], 1)


if __name__ == "__main__":
    unittest.main()
