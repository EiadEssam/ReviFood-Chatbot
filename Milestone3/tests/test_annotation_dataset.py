"""Focused tests for the human annotation dataset builder."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from Milestone3.sentiment.annotation_dataset import (
    AnnotationSelection,
    build_annotation_dataset,
    export_annotation_dataset,
)


def make_row(
    review_id: str,
    stars: str,
    weak_label: str,
    language: str,
    text: str,
    place_id: str = "place-1",
) -> dict[str, str]:
    return {
        "review_id": review_id,
        "place_id": place_id,
        "title": "Restaurant",
        "source_area": "Fifth Settlement",
        "text_raw": text,
        "text_final": text.casefold(),
        "detected_language": language,
        "original_language": language,
        "source_language": language,
        "published_at": "2026-12-15",
        "source_file": "source.json",
        "source_path": "/downloads/source.json",
        "source_index": "0",
        "stars": stars,
        "weak_label": weak_label,
    }


class AnnotationDatasetTest(unittest.TestCase):
    def test_all_three_star_and_balanced_heuristic_sample(self) -> None:
        rows = [
            make_row(
                f"neutral-{index}",
                "3",
                "neutral",
                "en",
                "Average experience",
            )
            for index in range(204)
        ]
        for weak_label, prefix, text, count in (
            ("positive", "positive", "This is bad", 33),
            ("negative", "negative", "This is good", 151),
        ):
            for index in range(count):
                language = (
                    "ar"
                    if index < 10
                    else "mixed"
                    if index < 12
                    else "en"
                )
                rows.append(
                    make_row(
                        f"{prefix}-{index}",
                        "5" if weak_label == "positive" else "1",
                        weak_label,
                        language,
                        text,
                    )
                )

        selection = build_annotation_dataset(
            rows,
            held_out_test_place_ids=set(),
        )

        self.assertEqual(selection.audit["selected_total"], 268)
        self.assertEqual(
            selection.audit["selection_reason_counts"],
            {
                "opposite_polarity_text": 64,
                "three_star_all": 204,
            },
        )
        self.assertEqual(
            selection.audit["weak_label_reference_counts"],
            {
                "negative": 32,
                "neutral": 204,
                "positive": 32,
            },
        )
        self.assertEqual(
            selection.audit["selected_language_counts"],
            {
                "ar": 20,
                "en": 244,
                "mixed": 4,
            },
        )

        annotation_ids = {
            row["review_id"] for row in selection.rows
        }
        self.assertEqual(
            len(annotation_ids),
            268,
        )
        self.assertEqual(
            sum(
                row["selection_reason"] == "three_star_all"
                for row in selection.rows
            ),
            204,
        )
        self.assertTrue(
            all(row["human_label"] == "" for row in selection.rows)
        )
        self.assertTrue(
            all(row["annotation_notes"] == "" for row in selection.rows)
        )
        self.assertFalse(
            any("weak_label" in row for row in selection.rows)
        )

    def test_test_place_overlap_and_export_are_safe(self) -> None:
        rows = [
            make_row(
                "neutral-1",
                "3",
                "neutral",
                "en",
                "Average",
                place_id="test-place",
            )
        ]
        with self.assertRaisesRegex(
            ValueError,
            "held-out test restaurant overlap",
        ):
            build_annotation_dataset(rows, {"test-place"})

        selection = AnnotationSelection(
            rows=(
                {
                    "review_id": "neutral-1",
                    "place_id": "place-1",
                    "title": "Restaurant",
                    "source_area": "Fifth Settlement",
                    "text_raw": "Average",
                    "detected_language": "en",
                    "original_language": "en",
                    "source_language": "en",
                    "published_at": "2026-12-15",
                    "source_file": "source.json",
                    "source_path": "/downloads/source.json",
                    "source_index": "0",
                    "selection_reason": "three_star_all",
                    "heuristic_matches": "",
                    "human_label": "",
                    "annotation_notes": "",
                },
            ),
            weak_label_reference=(
                {
                    "review_id": "neutral-1",
                    "place_id": "place-1",
                    "stars": "3",
                    "weak_label": "neutral",
                    "source_file": "source.json",
                    "source_index": "0",
                },
            ),
            audit={
                "human_label_options": [
                    "positive",
                    "negative",
                    "neutral",
                    "unclear",
                ],
            },
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotation_path = root / "annotation.csv"
            weak_path = root / "weak.csv"
            audit_path = root / "audit.json"
            export_annotation_dataset(
                selection,
                annotation_csv_path=annotation_path,
                weak_label_csv_path=weak_path,
                audit_json_path=audit_path,
            )
            with annotation_path.open(
                encoding="utf-8-sig", newline=""
            ) as handle:
                annotation_rows = list(csv.DictReader(handle))
            with weak_path.open(
                encoding="utf-8-sig", newline=""
            ) as handle:
                weak_rows = list(csv.DictReader(handle))
            audit = json.loads(audit_path.read_text(encoding="utf-8"))

            self.assertEqual(annotation_rows[0]["human_label"], "")
            self.assertEqual(annotation_rows[0]["annotation_notes"], "")
            self.assertNotIn("weak_label", annotation_rows[0])
            self.assertEqual(weak_rows[0]["weak_label"], "neutral")
            self.assertEqual(audit["human_label_options"], [
                "positive",
                "negative",
                "neutral",
                "unclear",
            ])


if __name__ == "__main__":
    unittest.main()
