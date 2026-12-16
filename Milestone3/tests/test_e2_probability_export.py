"""Tests for the standalone E2 probability exporter."""

from __future__ import annotations

import unittest

from Milestone3.sentiment.export_e2_probabilities import (
    export_e2_probabilities,
)


class E2ProbabilityExportTest(unittest.TestCase):
    def test_export_matches_existing_e2_predictions(self) -> None:
        result = export_e2_probabilities()
        self.assertEqual(len(result.rows), 2038)
        self.assertEqual(
            result.validation["review_ids_checked"],
            2038,
        )
        self.assertEqual(
            result.validation["review_id_mismatches"],
            0,
        )
        self.assertEqual(
            result.validation["prediction_mismatches"],
            0,
        )
        self.assertEqual(
            len(
                {
                    row["review_id"]
                    for row in result.rows
                }
            ),
            2038,
        )
        for row in result.rows:
            probabilities = (
                float(row["prob_negative"]),
                float(row["prob_neutral"]),
                float(row["prob_positive"]),
            )
            self.assertAlmostEqual(sum(probabilities), 1.0, places=6)
            self.assertTrue(all(0.0 <= value <= 1.0 for value in probabilities))


if __name__ == "__main__":
    unittest.main()
