"""Regression and corruption checks for the archived device benchmark."""

import unittest
from pathlib import Path

import pandas as pd

from analyze_a41 import summarize, validate


class TestDeviceAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "results/a41"
        cls.trials = pd.read_csv(root / "trials.csv")
        cls.diffs = pd.read_csv(root / "differences.csv")

    def test_archived_pairs_in_any_order(self):
        trials = self.trials.sample(frac=1, random_state=7)
        validate(trials, self.diffs)
        summary, pairs = summarize(trials, self.diffs, draws=100)
        self.assertEqual(
            summary.within3.to_dict(),
            {
                "cpu_default": 185,
                "cpu_no_prune": 175,
                "gpu_no_flash": 175,
                "gpu_default": 177,
            },
        )
        matched = pairs.set_index(["first", "second"]).loc[
            ("cpu_no_prune", "gpu_no_flash")
        ]
        self.assertEqual(matched.changed + matched.order_only, 0)
        self.assertEqual(matched.second_faster, 224)
        self.assertAlmostEqual(matched.time_ratio, 3.473, places=3)

    def test_duplicate_key(self):
        with self.assertRaisesRegex(ValueError, "trial keys"):
            validate(pd.concat([self.trials, self.trials.iloc[:1]]), self.diffs)

    def test_wrong_median(self):
        bad = self.trials.copy()
        bad.loc[0, "median_ms"] += 1
        with self.assertRaisesRegex(ValueError, "timings"):
            validate(bad, self.diffs)

    def test_corrupt_overlap(self):
        bad = self.diffs.copy()
        bad.loc[0, "shared"] += 1
        with self.assertRaisesRegex(ValueError, "correspondence totals"):
            validate(self.trials, bad)


if __name__ == "__main__":
    unittest.main()
