"""Focused tests for the raw enrichment adapter."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from Milestone3.contracts import SentimentLabel
from Milestone3.sentiment.enrichment import (
    EnrichmentDataError,
    export_enrichment_outputs,
    load_enrichment_data,
    process_enrichment_data,
)


REQUIRED = (
    "reviewId",
    "placeId",
    "title",
    "text",
    "stars",
    "publishedAtDate",
    "originalLanguage",
    "responseFromOwnerText",
    "textTranslated",
    "language",
)


def make_row(
    review_id: str,
    place_id: str,
    *,
    text: str | None = "Great food",
    stars: int = 5,
) -> dict[str, object]:
    return {
        "reviewId": review_id,
        "placeId": place_id,
        "title": "Restaurant",
        "text": text,
        "stars": stars,
        "publishedAtDate": "2026-12-15T12:00:00Z",
        "originalLanguage": "en",
        "responseFromOwnerText": None,
        "textTranslated": None,
        "language": "en",
    }


def write_xlsx(path: Path, place_areas: dict[str, str]) -> None:
    workbook = """<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
 <sheets><sheet name="places_clean" sheetId="1" r:id="rId1"/></sheets>
</workbook>"""
    relationships = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"
  Target="worksheets/sheet1.xml"/>
</Relationships>"""
    rows = [
        '<row r="1"><c r="A1" t="inlineStr"><is><t>placeId</t></is></c>'
        '<c r="B1" t="inlineStr"><is><t>area</t></is></c></row>'
    ]
    for index, (place_id, area) in enumerate(place_areas.items(), 2):
        rows.append(
            f'<row r="{index}">'
            f'<c r="A{index}" t="inlineStr"><is><t>{place_id}</t></is></c>'
            f'<c r="B{index}" t="inlineStr"><is><t>{area}</t></is></c>'
            "</row>"
        )
    sheet = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheetData>'
        + "".join(rows)
        + "</sheetData></worksheet>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/workbook.xml", workbook)
        archive.writestr("xl/_rels/workbook.xml.rels", relationships)
        archive.writestr("xl/worksheets/sheet1.xml", sheet)


class EnrichmentAdapterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.metadata = self.root / "metadata.xlsx"
        write_xlsx(
            self.metadata,
            {
                "place-1": "Fifth Settlement",
                "place-2": "Rehab/First Settlement",
                "place-test": "Fifth Settlement",
            },
        )
        self.original = self.root / "original.csv"
        with self.original.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=(
                    "reviewId",
                    "placeId",
                    "split",
                    "text_clean",
                    "text_model",
                ),
            )
            writer.writeheader()
            writer.writerow(
                {
                    "reviewId": "review-old",
                    "placeId": "place-1",
                    "split": "train",
                    "text_clean": "Great food",
                    "text_model": "great food",
                }
            )
            writer.writerow(
                {
                    "reviewId": "test-original-review",
                    "placeId": "place-test",
                    "split": "test",
                    "text_clean": "Test",
                    "text_model": "test",
                }
            )
            writer.writerow(
                {
                    "reviewId": "review-original-near",
                    "placeId": "place-1",
                    "split": "train",
                    "text_clean": "سيء جدا جدا جدا",
                    "text_model": "سيء جدا جدا جدا",
                }
            )
        self.candidates = self.root / "candidates.csv"
        with self.candidates.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=("reviewId",))
            writer.writeheader()
            writer.writerow({"reviewId": "review-candidate"})

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def write_raw(self, name: str, rows: list[dict[str, object]]) -> Path:
        path = self.root / name
        path.write_text(json.dumps(rows), encoding="utf-8")
        return path

    def load(self, paths: list[Path]):
        return load_enrichment_data(
            raw_paths=paths,
            metadata_path=self.metadata,
            original_dataset_path=self.original,
            candidate_path=self.candidates,
        )

    def test_loads_deduplicates_excludes_and_preserves_provenance(self) -> None:
        first = self.write_raw(
            "first.json",
            [
                make_row("review-1", "place-1"),
                make_row("review-1", "place-1", text="Duplicate"),
                make_row("review-test", "place-test", stars=1),
                make_row("review-old", "place-1", stars=4),
            ],
        )
        second = self.write_raw(
            "second.json",
            [
                make_row("review-1", "place-1", text="Across file"),
                make_row(
                    "review-candidate",
                    "place-2",
                    text="Neutral food good",
                    stars=3,
                ),
                make_row("review-2", "place-2", text="Good", stars=4),
                make_row("review-empty", "place-2", text=""),
            ],
        )

        result = self.load([first, second])

        self.assertEqual(
            [review.review_id for review in result.reviews],
            ["review-1", "review-candidate", "review-2"],
        )
        self.assertEqual(result.stats.input_rows, 8)
        self.assertEqual(result.stats.kept_rows, 3)
        self.assertEqual(result.stats.empty_text_rows, 1)
        self.assertEqual(result.stats.test_restaurant_rows, 1)
        self.assertEqual(result.stats.duplicate_review_rows, 2)
        self.assertEqual(result.stats.original_dataset_overlap_rows, 1)
        self.assertEqual(result.stats.candidate_overlap_rows, 1)
        self.assertEqual(
            result.stats.candidate_overlap_review_ids,
            ("review-candidate",),
        )
        self.assertEqual(
            result.stats.excluded_test_place_ids,
            ("place-test",),
        )

        first_review = result.reviews[0]
        self.assertEqual(first_review.text_raw, "Great food")
        self.assertEqual(first_review.source_area, "Fifth Settlement")
        self.assertEqual(first_review.weak_label, SentimentLabel.POSITIVE)
        self.assertIsNone(first_review.human_label)
        self.assertFalse(first_review.candidate_overlap)
        self.assertEqual(first_review.source_file, "first.json")
        self.assertEqual(first_review.source_index, 0)
        self.assertEqual(first_review.preprocessed.text_final, "great food")

        candidate = result.reviews[1]
        self.assertTrue(candidate.candidate_overlap)
        self.assertEqual(candidate.weak_label, SentimentLabel.NEUTRAL)
        self.assertEqual(candidate.source_area, "Rehab/First Settlement")
        self.assertEqual(candidate.original_language, "en")
        self.assertEqual(candidate.source_language, "en")

    def test_missing_required_field_raises(self) -> None:
        row = make_row("review-1", "place-1")
        del row["stars"]
        raw = self.write_raw("missing.json", [row])
        with self.assertRaisesRegex(EnrichmentDataError, "stars"):
            self.load([raw])

    def test_unknown_place_id_raises(self) -> None:
        raw = self.write_raw(
            "unknown.json",
            [make_row("review-1", "unknown-place")],
        )
        with self.assertRaisesRegex(
            EnrichmentDataError,
            "absent from restaurant metadata",
        ):
            self.load([raw])

    def test_process_filters_and_exports(self) -> None:
        raw = self.write_raw(
            "process.json",
            [
                make_row("review-1", "place-1"),
                make_row("review-exact-a", "place-1", text="Same text"),
                make_row("review-exact-b", "place-1", text="Same text"),
                make_row(
                    "review-near-original",
                    "place-1",
                    text="سيء جدا جدا",
                ),
                make_row(
                    "review-near-a",
                    "place-1",
                    text="هذا جيد جدا جدا",
                ),
                make_row(
                    "review-near-b",
                    "place-1",
                    text="هذا جيد جدا",
                ),
                make_row("review-short", "place-1", text="Hi"),
                make_row(
                    "review-candidate",
                    "place-2",
                    text="Neutral food good",
                    stars=3,
                ),
            ],
        )
        loaded = self.load([raw])
        processed = process_enrichment_data(
            loaded,
            original_dataset_path=self.original,
        )

        self.assertEqual(
            [review.review_id for review in processed.reviews],
            ["review-near-a", "review-candidate"],
        )
        self.assertEqual(
            processed.filter_stats.exact_original_review_ids,
            ("review-1",),
        )
        self.assertEqual(
            processed.filter_stats.exact_within_review_ids,
            ("review-exact-b",),
        )
        self.assertEqual(
            processed.filter_stats.near_original_review_ids,
            ("review-near-original",),
        )
        self.assertEqual(
            processed.filter_stats.near_enrichment_review_ids,
            ("review-near-b",),
        )
        self.assertEqual(
            processed.filter_stats.unusable_review_ids,
            ("review-exact-a", "review-short"),
        )
        self.assertEqual(
            processed.sentiment_distribution,
            (("neutral", 1), ("positive", 1)),
        )
        self.assertEqual(
            processed.language_distribution,
            (("ar", 1), ("en", 1)),
        )
        self.assertEqual(
            processed.three_star_candidates_by_language,
            (("en", ("review-candidate",)),),
        )

        csv_path = self.root / "clean.csv"
        audit_path = self.root / "audit.json"
        export_enrichment_outputs(
            processed,
            cleaned_csv_path=csv_path,
            audit_json_path=audit_path,
        )
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2)
        candidate = next(
            row for row in rows if row["review_id"] == "review-candidate"
        )
        self.assertEqual(candidate["weak_label"], "neutral")
        self.assertEqual(candidate["human_label"], "")
        self.assertEqual(candidate["place_id"], "place-2")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(
            audit["candidate_overlap"]["count"],
            1,
        )
        self.assertEqual(
            audit["candidate_overlap"]["final_count"],
            1,
        )
        self.assertEqual(
            audit["candidate_overlap"]["removed_count"],
            0,
        )
        self.assertEqual(
            audit["held_out_test_restaurants"]["remaining_place_ids"],
            [],
        )


if __name__ == "__main__":
    unittest.main()
