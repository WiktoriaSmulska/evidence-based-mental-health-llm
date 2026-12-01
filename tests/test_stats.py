"""Tests for the statistics helpers."""

import unittest

import numpy as np
import pandas as pd

from stats_utils import (
    bootstrap_ci,
    cohens_d_paired,
    holm_adjust,
    mixed_effects,
    paired_tests,
    power_analysis_paired,
    summarize_conditions,
)


class EffectSizeTests(unittest.TestCase):
    def test_paired_cohens_d(self):
        a = np.array([2.0, 3.0, 4.0, 5.0])
        b = np.array([1.0, 2.0, 2.5, 3.5])
        self.assertGreater(cohens_d_paired(a, b), 0)

    def test_paired_tests_are_two_sided(self):
        a = [3, 4, 5, 6, 7]
        b = [1, 2, 3, 4, 5]
        result = paired_tests(a, b)
        self.assertEqual(result["n"], 5)
        self.assertGreater(result["mean_diff"], 0)
        self.assertFalse(np.isnan(result["p_ttest"]))
        self.assertFalse(np.isnan(result["p_wilcoxon"]))
        self.assertGreater(result["ci_low"], 0)


class CorrectionTests(unittest.TestCase):
    def test_holm_adjust(self):
        adjusted = holm_adjust([0.01, 0.02, 0.03])
        self.assertAlmostEqual(adjusted[0], 0.03)
        self.assertAlmostEqual(adjusted[1], 0.04)
        self.assertAlmostEqual(adjusted[2], 0.04)

    def test_holm_handles_nan(self):
        adjusted = holm_adjust([0.01, float("nan"), 0.03])
        self.assertTrue(np.isnan(adjusted[1]))
        self.assertLessEqual(adjusted[0], 0.03)


class BootstrapTests(unittest.TestCase):
    def test_bootstrap_ci_contains_mean(self):
        values = [1, 2, 3, 4, 5, 6]
        low, high = bootstrap_ci(values, n_boot=500, seed=7)
        mean = np.mean(values)
        self.assertLessEqual(low, mean)
        self.assertGreaterEqual(high, mean)


class SummaryTests(unittest.TestCase):
    def test_summarize_conditions(self):
        frame = pd.DataFrame(
            {
                "condition": ["rag", "rag", "baseline", "baseline"],
                "metric": [1.0, 2.0, 0.0, 1.0],
            }
        )
        summary = summarize_conditions(frame, "metric")
        self.assertEqual(set(summary["condition"]), {"rag", "baseline"})
        self.assertTrue((summary["n"] == 2).all())


class OptionalStatsmodelsTests(unittest.TestCase):
    def test_power_analysis_returns_a_result(self):
        result = power_analysis_paired(0.5)
        self.assertIn("available", result)
        if result["available"]:
            self.assertGreater(result["required_n"], 0)

    def test_mixed_effects_returns_a_result(self):
        rows = []
        for scenario in range(8):
            for condition, shift in (("rag", 0.5), ("baseline", 0.0)):
                rows.append(
                    {
                        "scenario_id": f"s{scenario}",
                        "condition": condition,
                        "value": shift + 0.1 * scenario,
                    }
                )
        result = mixed_effects(pd.DataFrame(rows), "value")
        self.assertIn("available", result)


if __name__ == "__main__":
    unittest.main()
