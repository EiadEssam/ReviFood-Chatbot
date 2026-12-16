"""Leakage and enrichment-safety tests for Experiment E2."""

from __future__ import annotations

import unittest

from Milestone3.sentiment.e2_enriched_char import run_e2


class ExperimentE2Test(unittest.TestCase):
    def test_e2_uses_exact_e0_assignments_and_safe_enrichment(self) -> None:
        result = run_e2()
        self.assertEqual(len(result.rows), 4108)
        self.assertEqual(len(result.oof_predictions), 2038)
        self.assertEqual(
            len(
                {
                    row["review_id"]
                    for row in result.oof_predictions
                }
            ),
            2038,
        )
        self.assertTrue(
            all(
                row["original_dataset"] == "milestone1"
                for row in result.oof_predictions
            )
        )
        self.assertEqual(
            result.metrics["configuration"]["fold_assignment_reuse"],
            "exact E0 assignments",
        )
        self.assertEqual(
            result.metrics["configuration"]["enrichment_training_only"],
            True,
        )
        self.assertEqual(
            result.metrics["leakage_validation"][
                "train_validation_place_overlap_per_fold"
            ],
            0,
        )
        self.assertEqual(
            result.metrics["leakage_validation"][
                "validation_place_enrichment_overlap_per_fold"
            ],
            0,
        )
        self.assertEqual(
            result.metrics["leakage_validation"]["held_out_test_rows"],
            0,
        )
        self.assertEqual(
            result.metrics["leakage_validation"][
                "enrichment_oof_rows"
            ],
            0,
        )

        for fold in result.metrics["folds"]:
            self.assertGreater(
                fold["enrichment_train_rows"],
                0,
            )
            self.assertEqual(
                fold["train_rows"],
                fold["original_train_rows"]
                + fold["enrichment_train_rows"],
            )
            self.assertGreater(
                fold["training_sentiment_distribution"]["neutral"],
                0,
            )


if __name__ == "__main__":
    unittest.main()
