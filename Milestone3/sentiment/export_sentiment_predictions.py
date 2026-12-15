from pathlib import Path
import argparse
import csv
import hashlib
import json
import sqlite3

from Milestone3.sentiment.production import ProductionSentimentService

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "Milestone3" / "sentiment"

SOURCES = [
    (
        ROOT / "Milestone1" / "reviews_clean Yas.csv",
        "reviewId", "placeId", "language"
    ),
    (
        BASE / "enrichment_cleaned.csv",
        "review_id", "place_id", "detected_language"
    )
]

FIELDS = [
    "review_id",
    "place_id",
    "sentiment_label",
    "confidence",
    "is_uncertain",
    "model_version"
]


def load_reviews():
    reviews = {}

    for path, id_col, place_col, lang_col in SOURCES:
        with path.open(
            encoding="utf-8-sig", newline=""
        ) as f:
            for row in csv.DictReader(f):

                if row["usable"].strip().lower() != "true":
                    continue

                rid = row[id_col].strip()
                pid = row[place_col].strip()
                text = row["text_final"].strip()

                if not rid or not pid or not text:
                    continue

                if rid in reviews:
                    if reviews[rid][0] != pid:
                        raise ValueError(
                            f"Conflicting place ID: {rid}"
                        )
                    continue

                reviews[rid] = (
                    pid,
                    text,
                    row[lang_col]
                )

    return reviews


def fingerprint():
    paths = [source[0] for source in SOURCES]

    paths += [
        BASE / "final_models" / "deployment_policy.json",
        BASE / "production.py",
        Path(__file__)
    ]

    hashes = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }

    artifacts = BASE / "final_models"

    hashes["model_artifacts"] = [
        (str(p.relative_to(artifacts)),
         p.stat().st_size,
         p.stat().st_mtime_ns)
        for p in sorted(artifacts.rglob("*"))
        if p.is_file()
    ]

    return json.dumps(hashes, sort_keys=True)


def export_csv(path, fields, rows):
    temp = path.with_suffix(".tmp")

    with temp.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)

    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()

    reviews = load_reviews()

    print("Eligible reviews:", len(reviews))
    print("Restaurants:", len({
        value[0] for value in reviews.values()
    }))

    assert len(reviews) == 4487

    if args.limit is not None:
        if args.limit < 2:
            parser.error("--limit must be at least 2")

        out = BASE / "export_smoke"

        ar = [
            r for r in reviews.items()
            if r[1][2] == "ar"
        ]

        other = [
            r for r in reviews.items()
            if r[1][2] != "ar"
        ]

        items = (
            ar[:args.limit // 2]
            + other[:args.limit - args.limit // 2]
        )

    else:
        out = BASE
        items = list(reviews.items())

    out.mkdir(parents=True, exist_ok=True)

    service = ProductionSentimentService()

    version = service.policy["model_version"]

    db = sqlite3.connect(out / "export_state.sqlite")

    try:
        db.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                review_id TEXT PRIMARY KEY,
                place_id TEXT NOT NULL,
                sentiment_label TEXT NOT NULL,
                confidence REAL NOT NULL,
                is_uncertain INTEGER NOT NULL,
                model_version TEXT NOT NULL
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS failures (
                review_id TEXT PRIMARY KEY,
                place_id TEXT NOT NULL,
                error TEXT NOT NULL
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)

        signature = fingerprint()

        previous = db.execute(
            "SELECT value FROM metadata "
            "WHERE key = 'fingerprint'"
        ).fetchone()

        if previous is not None:
            if previous[0] != signature:
                raise RuntimeError(
                    "Source or model configuration changed. "
                    "Do not reuse this checkpoint."
                )
        else:
            db.execute(
                "INSERT INTO metadata VALUES (?, ?)",
                ("fingerprint", signature)
            )

        db.commit()

        done = {
            r[0] for r in db.execute(
                "SELECT review_id FROM predictions"
            )
        }

        failed = {
            r[0] for r in db.execute(
                "SELECT review_id FROM failures"
            )
        }

        consecutive_errors = 0

        for i, (rid, data) in enumerate(items, 1):

            if rid in done:
                continue

            if rid in failed and not args.retry_failed:
                continue

            pid, text, language = data

            try:
                prediction = service.predict_preprocessed(
                    text, language
                )

                label = prediction.label.value

                if label not in {
                    "positive", "negative", "neutral"
                }:
                    raise ValueError("Invalid sentiment label")

                confidence = float(prediction.confidence)

                if not 0 <= confidence <= 1:
                    raise ValueError("Invalid confidence")

                uncertain = (
                    prediction.uncertain
                    or label == "neutral"
                )

            except Exception as error:

                db.execute(
                    "INSERT OR REPLACE INTO failures "
                    "VALUES (?, ?, ?)",
                    (rid, pid, str(error))
                )

                db.commit()

                print(f"FAILED {rid}: {error}")

                consecutive_errors += 1

                if consecutive_errors >= 5:
                    print("Stopped: repeated inference failures")
                    break

                continue

            db.execute(
                "INSERT INTO predictions "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    rid,
                    pid,
                    label,
                    confidence,
                    int(uncertain),
                    version
                )
            )

            db.execute(
                "DELETE FROM failures WHERE review_id = ?",
                (rid,)
            )

            db.commit()

            consecutive_errors = 0

            if i % 25 == 0 or args.limit is not None:
                print(
                    f"Progress: {i}/{len(items)}",
                    flush=True
                )

        rows = db.execute(
            "SELECT * FROM predictions ORDER BY review_id"
        ).fetchall()

        errors = db.execute(
            "SELECT * FROM failures ORDER BY review_id"
        ).fetchall()

        export_csv(
            out / "sentiment_predictions.csv",
            FIELDS,
            rows
        )

        export_csv(
            out / "sentiment_failures.csv",
            ["review_id", "place_id", "error"],
            errors
        )

        trusted = sum(
            r[2] in {"positive", "negative"}
            and not r[4]
            for r in rows
        )

        print("\n===== EXPORT SUMMARY =====")
        print("Successful predictions:", len(rows))
        print("Failed reviews:", len(errors))
        print("Trusted signals:", trusted)
        print("Excluded signals:", len(rows) - trusted)
        print("Output:", out)

    finally:
        db.close()


if __name__ == "__main__":
    main()
