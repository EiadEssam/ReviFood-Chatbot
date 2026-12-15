"""Leakage and assignment-reuse tests for Experiment E1."""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from Milestone3.sentiment.e1_word_char import (
    ExperimentE1Error,
    run_e1,
)


class ExperimentE1Test(unittest.TestCase):
    def test_exact_e0_assignments_are_reused(self) -> None:
        result = run_e1()
        self.assertEqual(len(result.rows), 2038)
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
        self.assertEqual(
            result.metrics["configuration"]["fold_assignment_reuse"],
            "exact E0 assignments",
        )
        self.assertEqual(
            result.metrics["leakage_validation"]["place_overlap_per_fold"],
            0,
        )
        self.assertEqual(
            result.metrics["leakage_validation"]["held_out_test_rows"],
            0,
        )
        self.assertEqual(
            result.metrics["leakage_validation"]["enrichment_rows"],
            0,
        )

    def test_invalid_assignment_count_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "assignments.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=(
                        "review_id",
                        "place_id",
                        "fold",
                        "is_train",
                        "is_validation",
                        "source_split",
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "review_id": "review",
                        "place_id": "place",
                        "fold": "1",
                        "is_train": "True",
                        "is_validation": "False",
                        "source_split": "train",
                    }
                )
            with self.assertRaisesRegex(
                ExperimentE1Error,
                "10,190",
            ):
                run_e1(e0_assignments_csv_path=path)


if __name__ == "__main__":
    unittest.main()
