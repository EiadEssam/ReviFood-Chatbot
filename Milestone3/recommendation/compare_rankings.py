"""Compare the ranking methods on every location x cuisine query (Phase 6).

Run from the repository root:

    py -m Milestone3.recommendation.compare_rankings [--top-k 5] [--out PATH]

Writes a Markdown report (default: recommendation/docs/RANKING_COMPARISON.md)
with, for each pair of methods, how much their top-k lists overlap, and the
full top-k lists of the three methods for a few example queries.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from .ranking import RankingConfig
from .service import LOCATION_OPTIONS, SQLiteRecommendationService

METHODS = {
    "raw": RankingConfig(method="raw"),
    "bayesian": RankingConfig(method="bayesian"),
    "hybrid": RankingConfig(method="hybrid"),
    "hybrid_w50": RankingConfig(method="hybrid", sentiment_weight=0.5),
}
EXAMPLES = (("fifth_settlement", "pizza"), ("first_settlement", "burgers"),
            ("al_rehab", None), ("fifth_settlement", "egyptian"))
DEFAULT_OUT = Path(__file__).resolve().parent / "docs" / "RANKING_COMPARISON.md"


def top_ids(service: SQLiteRecommendationService, location: str, cuisine: Optional[str],
            k: int) -> list[str]:
    return [s.candidate.place_id for s in service.explain_ranking(location, cuisine)[:k]]


def compare(db_path: Optional[Path] = None, top_k: int = 5) -> str:
    services = {name: SQLiteRecommendationService(db_path, cfg) for name, cfg in METHODS.items()}
    base = services["hybrid"]
    queries = [(loc.location_id, None) for loc in LOCATION_OPTIONS]
    for loc in LOCATION_OPTIONS:
        queries += [(loc.location_id, c.cuisine_id) for c in base.get_supported_cuisines(loc.location_id)]

    lists = {name: {q: top_ids(s, *q, top_k) for q in queries} for name, s in services.items()}
    lines = [f"# Ranking comparison (top {top_k})", "",
             f"{len(queries)} queries: each location alone and with every cuisine it has.", "",
             "Overlap = share of restaurants two methods both put in the top list; "
             "same #1 = both methods pick the same first restaurant.", "",
             "| Methods | Mean overlap | Same #1 | Identical lists |", "|---|---:|---:|---:|"]
    names = list(METHODS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlaps, same_first, identical = [], 0, 0
            for q in queries:
                la, lb = lists[a][q], lists[b][q]
                if not la and not lb:
                    continue
                overlaps.append(len(set(la) & set(lb)) / max(len(la), len(lb)))
                same_first += bool(la and lb and la[0] == lb[0])
                identical += la == lb
            n = len(overlaps)
            lines.append(f"| {a} vs {b} | {sum(overlaps) / n:.0%} | {same_first}/{n} | {identical}/{n} |")

    hybrid_rows = [s for q in queries for s in base.explain_ranking(*q)[:top_k]]
    used = sum(s.used_sentiment for s in hybrid_rows)
    lines += ["", f"In the hybrid top lists, {used} of {len(hybrid_rows)} entries "
              f"({used / len(hybrid_rows):.0%}) had enough trusted reviews "
              f"(>= {base.config.min_trusted}) for sentiment to count; the rest were ranked "
              "by the Bayesian rating alone.", "", "## Examples", ""]
    for location, cuisine in EXAMPLES:
        lines += [f"### {location} / {cuisine or 'any cuisine'}", "",
                  "| # | raw | bayesian | hybrid |", "|---:|---|---|---|"]
        cols = {}
        for name in ("raw", "bayesian", "hybrid"):
            cols[name] = [
                f"{s.candidate.title} ({s.candidate.total_score}, {s.candidate.reviews_count}"
                + (f", {s.candidate.trusted_positive}+/{s.candidate.trusted_negative}-" if s.used_sentiment else "")
                + f") {s.score:.2f}"
                for s in services[name].explain_ranking(location, cuisine)[:top_k]]
        for r in range(max(len(c) for c in cols.values())):
            cells = [cols[n][r].replace("|", "/") if r < len(cols[n]) else "" for n in ("raw", "bayesian", "hybrid")]
            lines.append(f"| {r + 1} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["Entries: title (Google rating, number of ratings[, trusted positive/negative "
              "reviews when sentiment was used]) score."]
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    report = compare(args.db, args.top_k)
    args.out.write_text(report, encoding="utf-8")
    print(report)
    print(f"Written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
