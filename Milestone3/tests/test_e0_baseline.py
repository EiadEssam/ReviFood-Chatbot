"""Leakage and reproducibility tests for Experiment E0."""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from Milestone3.sentiment.e0_baseline import (
    ExperimentE0Error,
    run_e0,
)


def make_row(
    review_id: str,
    place_id: str,
    split: str,
    sentiment: str,
) -> dict[str, str]:
    return {
        "reviewId": review_id,
        "placeId": place_id,
        "text_final": "good food",
        "sentiment": sentiment,
        "usable": "True",
        "split": split,
    }


class ExperimentE0Test(unittest.TestCase):
    def test_requires_exact_original_development_count(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "original.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=(
                        "reviewId",
                        "placeId",
                        "text_final",
                        "sentiment",
                        "usable",
                        "split",
                    ),
                )
                writer.writeheader()
                writer.writerows(
                    [
                        make_row(
                            "review-1",
                            "place-1",
                            "train",
                            "positive",
                        )
                    ]
                )
            with self.assertRaisesRegex(
                ExperimentE0Error,
                "exactly 2,038",
            ):
                run_e0(path)

    def test_fold_assignments_have_no_place_overlap(self) -> None:
        result = run_e0()
        assignments = result.fold_assignments
        for fold in range(1, 6):
            fold_rows = [
                row for row in assignments if row["fold"] == str(fold)
            ]
            train_places = {
                row["place_id"]
                for row in fold_rows
                if row["is_train"] == "True"
            }
            validation_places = {
                row["place_id"]
                for row in fold_rows
                if row["is_validation"] == "True"
            }
            self.assertTrue(
                train_places.isdisjoint(validation_places)
            )

        self.assertEqual(
            len({row["review_id"] for row in result.oof_predictions}),
            2038,
        )
        self.assertEqual(
            len({row["reviewId"] for row in result.rows}),
            2038,
        )
        self.assertTrue(
            all(row["split"] in {"train", "val"} for row in result.rows)
        )
        self.assertIn("fold_mean", result.metrics["comparison"])
        self.assertIn("oof", result.metrics["comparison"])


if __name__ == "__main__":
    unittest.main()
