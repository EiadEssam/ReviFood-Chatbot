"""Tests for the data-quality checks: a clean synthetic database passes, and
each planted problem is caught by the right check."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from Milestone3.recommendation.database import quality_check as qc
from Milestone3.recommendation.tests.test_service import make_db


def failed(result) -> dict[str, list]:
    return {c.check_id: c.issues for c in result if c.issues}


class QualityCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "q.db"
        make_db(self.db_path)
        # Give each place a star distribution that adds up to its rating count and
        # averages to its rating, as Google data does.
        with closing(sqlite3.connect(self.db_path)) as db:
            for pid, score, count in db.execute(
                    "SELECT place_id, total_score, reviews_count FROM restaurants").fetchall():
                low = int(score)
                high = round(count * (score - low))
                stars = {s: 0 for s in range(1, 6)}
                stars[low] = count - high
                if high:
                    stars[min(low + 1, 5)] += high
                db.execute("UPDATE restaurants SET one_star = ?, two_star = ?, three_star = ?,"
                           " four_star = ?, five_star = ? WHERE place_id = ?",
                           (*stars.values(), pid))
            db.commit()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def execute(self, sql: str, *params) -> None:
        with closing(sqlite3.connect(self.db_path)) as db:
            db.execute(sql, params)
            db.commit()

    def errors(self) -> set[str]:
        result, _ = qc.run(self.db_path)
        return {c.check_id for c in result if c.severity == "error" and c.issues}

    def test_clean_database_has_no_errors(self):
        self.assertEqual(self.errors(), set())

    def test_rating_outside_range(self):
        self.execute("UPDATE restaurants SET total_score = 6.1 WHERE place_id = 'P1'")
        self.assertIn("R02", self.errors())

    def test_star_distribution_mismatch(self):
        self.execute("UPDATE restaurants SET five_star = 999 WHERE place_id = 'P1'")
        self.assertIn("R03", self.errors())

    def test_coordinates_outside_new_cairo(self):
        self.execute("UPDATE restaurants SET latitude = 30.07, longitude = 31.02 WHERE place_id = 'P1'")
        self.assertIn("R04", self.errors())

    def test_closed_but_recommendable(self):
        self.execute("UPDATE restaurants SET permanently_closed = 1 WHERE place_id = 'P1'")
        self.assertIn("R05", self.errors())

    def test_weak_label_against_stars(self):
        self.execute("UPDATE reviews SET weak_label = 'positive' WHERE review_id = 'V4'")
        self.assertIn("V02", self.errors())

    def test_future_review_date(self):
        self.execute("UPDATE reviews SET published_at = '2999-01-01T00:00:00Z' WHERE review_id = 'V1'")
        self.assertIn("V04", self.errors())

    def test_duplicate_listing_and_hotline(self):
        # P1's twin 10 m away, with a hotline mangled by the source.
        self.execute(
            "INSERT INTO restaurants (place_id, title, source_area, source_file, url, latitude, longitude,"
            " is_recommendable, exclusion_reason, phone)"
            " VALUES ('P1b', 'Pizza Palace', 'Fifth Settlement', 'test', 'https://maps.example',"
            " 30.00009, 31.4, 0, 'no_google_rating', '+20 0219066')")
        result, _ = qc.run(self.db_path)
        found = failed(result)
        self.assertIn("R09", found)
        self.assertIn("hotline 19066", found["R16"][0].detail)

    def test_phone_formats(self):
        self.assertEqual(qc._hotline("+20 0219066"), "19066")
        self.assertEqual(qc._hotline("+20 2019914"), "19914")
        self.assertEqual(qc._hotline("+20 219606"), "19606")
        self.assertIsNone(qc._hotline("+20 2 24285070"))       # Cairo landline
        self.assertTrue(qc.EGYPT_MOBILE.match("+20 10 12256222"))

    def test_report_and_issue_file(self):
        result, ctx = qc.run(self.db_path)
        text = qc.report(result, ctx)
        self.assertIn("| R01 |", text)
        issues = Path(self.tmp.name) / "issues.csv"
        qc.write_issues(result, issues)
        self.assertTrue(issues.read_text(encoding="utf-8-sig").startswith("check_id,"))

    def test_exit_codes(self):
        out = Path(self.tmp.name)
        args = ["--db", str(self.db_path), "--report", str(out / "r.md"), "--issues", str(out / "i.csv")]
        self.assertEqual(qc.main(args), 0)
        self.execute("UPDATE restaurants SET total_score = 9 WHERE place_id = 'P1'")
        self.assertEqual(qc.main(args), 1)


if __name__ == "__main__":
    unittest.main()
