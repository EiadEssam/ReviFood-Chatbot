"""Focused tests for neutral candidate selection."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from Milestone3.sentiment.neutral_candidates import (
    build_neutral_candidate_dataset,
    export_neutral_candidate_dataset,
)


def make_row(
    review_id: str,
    text: str,
    language: str,
    place_id: str = "place-1",
) -> dict[str, str]:
    return {
        "review_id": review_id,
        "place_id": place_id,
        "text_raw": text,
        "text_final": text.casefold(),
        "detected_language": language,
        "source_file": "source.json",
        "source_path": "/downloads/source.json",
        "source_index": "0",
    }


class NeutralCandidateTest(unittest.TestCase):
    def test_excludes_annotated_and_ranks_neutral_evidence(self) -> None:
        rows = [
            make_row(
                "annotated",
                "The food was great but service was bad",
                "en",
            ),
            make_row(
                "mixed",
                "The food was great but service was bad",
                "en",
            ),
            make_row(
                "moderate",
                "The place is okay and the food is average",
                "en",
            ),
            make_row(
                "factual",
                "The branch is located at this address",
                "en",
            ),
            make_row(
                "arabic",
                "الاكل جيد لكن الخدمة بطيئة",
                "ar",
            ),
            make_row(
                "positive",
                "The food was excellent",
                "en",
            ),
        ]
        result = build_neutral_candidate_dataset(
            rows,
            annotated_review_ids={"annotated"},
            held_out_test_place_ids=set(),
        )

        self.assertEqual(len(result.blind_rows), 5)
        self.assertEqual(
            [candidate.review_id for candidate in result.candidates],
            ["arabic", "mixed", "moderate"],
        )
        self.assertEqual(
            result.candidates[0].selection_reason,
            "mixed_polarity|contrast_pattern|"
            "mixed_contrast",
        )
        self.assertEqual(
            result.audit["candidate_language_counts"],
            {"ar": 1, "en": 2},
        )
        self.assertEqual(
            result.audit["candidate_reason_counts"]["mixed_polarity"],
            2,
        )

    def test_test_place_overlap_and_export_are_safe(self) -> None:
        rows = [
            make_row(
                "test-review",
                "The food was okay",
                "en",
                place_id="test-place",
            )
        ]
        with self.assertRaisesRegex(
            ValueError,
            "held-out test restaurant overlap",
        ):
            build_neutral_candidate_dataset(
                rows,
                annotated_review_ids=set(),
                held_out_test_place_ids={"test-place"},
            )

        result = build_neutral_candidate_dataset(
            [
                make_row(
                    "remaining",
                    "The food was okay",
                    "en",
                )
            ],
            annotated_review_ids=set(),
            held_out_test_place_ids=set(),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            blind_path = root / "blind.csv"
            candidate_path = root / "candidate.csv"
            audit_path = root / "audit.json"
            export_neutral_candidate_dataset(
                result,
                blind_csv_path=blind_path,
                candidate_csv_path=candidate_path,
                audit_json_path=audit_path,
            )
            with blind_path.open(
                encoding="utf-8-sig", newline=""
            ) as handle:
                blind_rows = list(csv.DictReader(handle))
            with candidate_path.open(
                encoding="utf-8-sig", newline=""
            ) as handle:
                candidate_rows = list(csv.DictReader(handle))
            audit = json.loads(audit_path.read_text(encoding="utf-8"))

            self.assertEqual(len(blind_rows), 1)
            self.assertEqual(blind_rows[0]["human_label"], "")
            self.assertEqual(blind_rows[0]["annotation_notes"], "")
            self.assertEqual(len(candidate_rows), 1)
            self.assertEqual(candidate_rows[0]["human_label"], "")
            self.assertEqual(candidate_rows[0]["annotation_notes"], "")
            self.assertNotIn("stars", candidate_rows[0])
            self.assertNotIn("weak_label", candidate_rows[0])
            self.assertEqual(
                audit["held_out_test_restaurants"]["remaining_place_ids"],
                [],
            )


if __name__ == "__main__":
    unittest.main()
