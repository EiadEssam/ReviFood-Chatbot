"""Focused tests for final development dataset assembly."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from Milestone3.sentiment.final_dataset import (
    FinalDatasetError,
    build_final_dataset,
    export_final_dataset,
    filter_enrichment_for_validation_places,
)


def original_row(
    review_id: str,
    place_id: str,
    split: str,
    sentiment: str,
) -> dict[str, str]:
    return {
        "reviewId": review_id,
        "placeId": place_id,
        "title": "Original",
        "area": "Fifth Settlement",
        "text_raw": "Original text",
        "text_clean": "original text",
        "text_emoji_text": "original text",
        "text_model": "original text",
        "text_final": "original text",
        "text_tfidf": "original text",
        "language": "en",
        "sentiment": sentiment,
        "usable": "True",
        "split": split,
    }


def enrichment_row(
    review_id: str,
    place_id: str,
    weak_label: str,
) -> dict[str, str]:
    return {
        "review_id": review_id,
        "place_id": place_id,
        "title": "Enrichment",
        "source_area": "Fifth Settlement",
        "text_raw": "Enrichment text",
        "text_clean": "enrichment text",
        "text_emoji_text": "enrichment text",
        "text_model": "enrichment text",
        "text_final": "enrichment text",
        "text_tfidf": "enrichment text",
        "detected_language": "en",
        "original_language": "en",
        "source_language": "en",
        "published_at": "2026-12-15",
        "weak_label": weak_label,
        "source_file": "source.json",
        "source_path": "/downloads/source.json",
        "source_index": "0",
    }


def annotation_row(
    review_id: str,
    place_id: str,
    label: str,
) -> dict[str, str]:
    return {
        "review_id": review_id,
        "place_id": place_id,
        "human_label": label,
        "annotation_notes": "test note",
        "source_index": "0",
    }


class FinalDatasetTest(unittest.TestCase):
    def test_merge_prioritizes_annotations_and_expected_totals(self) -> None:
        original = [
            original_row("original-train", "place-original", "train", "positive"),
            original_row("original-val", "place-original", "val", "negative"),
            original_row("original-test", "place-test", "test", "neutral"),
        ]
        enrichment = [
            enrichment_row("enrichment-1", "place-enrichment", "neutral"),
            enrichment_row("enrichment-2", "place-enrichment", "positive"),
            enrichment_row("enrichment-3", "place-enrichment", "negative"),
        ]
        human = [
            annotation_row("enrichment-1", "place-enrichment", "positive"),
            annotation_row("enrichment-2", "place-enrichment", "unclear"),
        ]
        recovery = [
            annotation_row("enrichment-3", "place-enrichment", "neutral"),
        ]

        result = build_final_dataset(
            original,
            enrichment,
            human,
            recovery,
            expected_development_total=4,
            expected_neutral_total=1,
        )

        self.assertEqual(len(result.rows), 4)
        self.assertEqual(
            result.audit["actual_totals"],
            {
                "development_reviews": 4,
                "neutral_reviews": 1,
            },
        )
        self.assertEqual(
            result.audit["discrepancies"],
            {
                "development_total": 0,
                "neutral_total": 0,
            },
        )
        by_id = {row["review_id"]: row for row in result.rows}
        self.assertEqual(by_id["enrichment-1"]["sentiment"], "positive")
        self.assertEqual(
            by_id["enrichment-1"]["label_source"],
            "human_annotation_completed.csv",
        )
        self.assertEqual(
            by_id["enrichment-1"]["annotation_provenance"],
            "ai_assisted",
        )
        self.assertEqual(by_id["enrichment-1"]["weak_label"], "neutral")
        self.assertEqual(by_id["enrichment-1"]["original_sentiment"], "neutral")
        self.assertNotIn("enrichment-2", by_id)
        self.assertEqual(by_id["enrichment-3"]["sentiment"], "neutral")
        self.assertEqual(
            by_id["enrichment-3"]["label_source"],
            "neutral_recovery_completed.csv",
        )
        self.assertEqual(
            by_id["original-train"]["split"],
            "train",
        )
        self.assertEqual(
            by_id["original-val"]["split"],
            "val",
        )
        self.assertNotIn("original-test", by_id)
        self.assertEqual(
            result.audit["original_dataset"]["test_rows"],
            1,
        )

    def test_validation_and_conflict_checks(self) -> None:
        original = [
            original_row("original", "place-original", "train", "positive")
        ]
        enrichment = [
            enrichment_row("enrichment", "place-enrichment", "neutral")
        ]
        human = [
            annotation_row("enrichment", "place-enrichment", "positive")
        ]
        recovery = [
            annotation_row("enrichment", "place-enrichment", "negative")
        ]
        with self.assertRaisesRegex(FinalDatasetError, "label conflicts"):
            build_final_dataset(
                original,
                enrichment,
                human,
                recovery,
                expected_development_total=2,
                expected_neutral_total=0,
            )

        invalid = [
            annotation_row("enrichment", "place-enrichment", "invalid")
        ]
        with self.assertRaisesRegex(FinalDatasetError, "invalid label"):
            build_final_dataset(
                original,
                enrichment,
                invalid,
                [],
                expected_development_total=2,
                expected_neutral_total=0,
            )

    def test_duplicate_test_overlap_and_fold_filter(self) -> None:
        original = [
            original_row("original", "place-test", "test", "positive")
        ]
        enrichment = [
            enrichment_row("enrichment", "place-test", "neutral")
        ]
        with self.assertRaisesRegex(FinalDatasetError, "held-out test"):
            build_final_dataset(
                original,
                enrichment,
                [],
                [],
                expected_development_total=1,
                expected_neutral_total=0,
            )

        rows = [
            {
                "review_id": "original",
                "place_id": "place-original",
                "original_dataset": "milestone1",
            },
            {
                "review_id": "enrichment-val",
                "place_id": "place-val",
                "original_dataset": "enrichment",
            },
            {
                "review_id": "enrichment-safe",
                "place_id": "place-safe",
                "original_dataset": "enrichment",
            },
        ]
        filtered = filter_enrichment_for_validation_places(
            rows,
            {"place-val"},
        )
        self.assertEqual(
            [row["review_id"] for row in filtered],
            ["original", "enrichment-safe"],
        )

    def test_export_preserves_fields_and_audit(self) -> None:
        result = build_final_dataset(
            [
                original_row(
                    "original",
                    "place-original",
                    "train",
                    "positive",
                )
            ],
            [
                enrichment_row(
                    "enrichment",
                    "place-enrichment",
                    "neutral",
                )
            ],
            [],
            [],
            expected_development_total=2,
            expected_neutral_total=1,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            csv_path = root / "final.csv"
            audit_path = root / "audit.json"
            export_final_dataset(
                result,
                final_csv_path=csv_path,
                audit_json_path=audit_path,
            )
            with csv_path.open(
                encoding="utf-8-sig", newline=""
            ) as handle:
                rows = list(csv.DictReader(handle))
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            self.assertEqual(len(rows), 2)
            self.assertEqual(
                audit["discrepancies"],
                {
                    "development_total": 0,
                    "neutral_total": 0,
                },
            )
            self.assertEqual(
                audit["cv_fold_safety"]["enrichment_split"],
                "train",
            )


if __name__ == "__main__":
    unittest.main()
