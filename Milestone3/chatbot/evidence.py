"""Review evidence under the sentiment module's reliability rules.

Only *stored* predictions are used for reviews in the dataset. A prediction is
trusted when it is not uncertain and its label is positive or negative; neutral
and uncertain ones are excluded and never counted as negative feedback.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

from ..contracts import (
    RecommendationService,
    RestaurantRecord,
    ReviewRecord,
    SentimentLabel,
    SentimentPrediction,
)
from .nlu.text import detect_language

MIN_TRUSTED = 3  # team design choice, used when the service does not decide
_BREAK = re.compile(r"<br\s*/?>", re.IGNORECASE)


@dataclass(frozen=True)
class SentimentSummary:
    positive: int = 0  # trusted
    negative: int = 0  # trusted
    excluded: int = 0  # neutral or uncertain
    trusted: int = 0
    enough: bool = False
    positive_percent: int | None = None  # None unless there is enough evidence
    negative_percent: int | None = None

    @classmethod
    def of(
        cls, positive: int, negative: int, excluded: int, enough: bool | None = None
    ) -> "SentimentSummary":
        trusted = positive + negative
        if enough is None:
            enough = trusted >= MIN_TRUSTED
        percent = round(100 * positive / trusted) if enough and trusted else None
        return cls(
            positive, negative, excluded, trusted, bool(enough and trusted), percent,
            None if percent is None else 100 - percent,
        )  # fmt: skip


@dataclass(frozen=True)
class RankFacts:
    """How the recommendation module ranked a restaurant. Nothing is recomputed."""

    position: int
    out_of: int
    score: float
    rating_part: float
    sentiment_part: float | None
    used_sentiment: bool


@dataclass(frozen=True)
class PlaceProfile:
    """One restaurant with everything the interface may show about it."""

    place: RestaurantRecord
    sentiment: SentimentSummary
    area: str | None = None  # labels in the reply language
    cuisine: str | None = None
    reviews_in_data: int = 0
    written_reviews: int = 0
    excerpts: tuple[ReviewRecord, ...] = ()
    rank: RankFacts | None = None


def is_trusted(prediction: SentimentPrediction | None) -> bool:
    return (
        prediction is not None
        and not prediction.uncertain
        and prediction.label in (SentimentLabel.POSITIVE, SentimentLabel.NEGATIVE)
    )


def review_text(review: ReviewRecord) -> str:
    """The customer's exact words; the scraper's <br> becomes a line break."""
    return _BREAK.sub("\n", review.text_raw or "").strip()


def contradicts_stars(review: ReviewRecord) -> bool:
    """A trusted label against the customer's own stars (positive with 1-2 stars).

    It still counts in the statistics, which follow the sentiment module, but it
    is never showcased as an example of that opinion.
    """
    prediction, stars = review.predicted_sentiment, review.original_rating
    if prediction is None or stars is None:
        return False
    if prediction.label is SentimentLabel.POSITIVE:
        return stars <= 2
    return prediction.label is SentimentLabel.NEGATIVE and stars >= 4


def summarize(reviews: Sequence[ReviewRecord]) -> SentimentSummary:
    scored = [r.predicted_sentiment for r in reviews if r.predicted_sentiment]
    trusted = [p.label for p in scored if is_trusted(p)]
    positive = trusted.count(SentimentLabel.POSITIVE)
    return SentimentSummary.of(
        positive, len(trusted) - positive, len(scored) - len(trusted)
    )


def unique_texts(reviews: Sequence[ReviewRecord]) -> tuple[ReviewRecord, ...]:
    """Drop a text already seen in this list, keeping the first one.

    The dataset's duplicate flag is not used: it also marks every copy of a short
    comment that different restaurants received.
    """
    seen: dict[str, ReviewRecord] = {}
    for review in reviews:
        seen.setdefault(review_text(review).casefold(), review)
    return tuple(seen.values())


def group_by_opinion(
    reviews: Sequence[ReviewRecord], lead: int = 2
) -> tuple[ReviewRecord, ...]:
    """Liked, then disliked, then the rest; each group keeps its order.

    The first ``lead`` of both opinions come first, so the reviews shown before
    "show more" never hold one side only. A label that contradicts the stars,
    or is not trusted, belongs to the rest.
    """
    groups: dict[SentimentLabel | None, list[ReviewRecord]] = {
        SentimentLabel.POSITIVE: [], SentimentLabel.NEGATIVE: [], None: [],
    }  # fmt: skip
    for review in reviews:
        prediction = review.predicted_sentiment
        clear = is_trusted(prediction) and not contradicts_stars(review)
        groups[prediction.label if clear and prediction else None].append(review)
    liked, disliked, rest = groups.values()
    return (
        *liked[:lead], *disliked[:lead], *liked[lead:], *disliked[lead:], *rest
    )  # fmt: skip


def filter_reviews(
    reviews: Sequence[ReviewRecord], wanted: str
) -> tuple[tuple[ReviewRecord, ...], str]:
    """Keep reviews with the wanted opinion; also return what the choice rests on.

    Trusted predictions decide. If no review has any prediction, the customer's
    own stars are used, and the reply says so. Keywords are not used: a review
    that mentions "service" is not a complaint.
    """
    if any(review.predicted_sentiment is not None for review in reviews):
        label = SentimentLabel(wanted)
        kept = tuple(
            r
            for r in reviews
            if is_trusted(r.predicted_sentiment)
            and r.predicted_sentiment is not None
            and r.predicted_sentiment.label is label
            and not contradicts_stars(r)
        )
        return kept, "predictions"
    stars = (1, 2) if wanted == "negative" else (4, 5)
    return tuple(r for r in reviews if r.original_rating in stars), "stars"


class EvidenceReader:
    """Collects evidence for a restaurant through the recommendation service."""

    def __init__(self, service: RecommendationService) -> None:
        self._service = service

    def summary(
        self, place_id: str, reviews: Sequence[ReviewRecord]
    ) -> SentimentSummary:
        """Prefer the module's own counts; otherwise count the reviews we were given."""
        getter = getattr(self._service, "get_sentiment_summary", None)
        if getter is None:
            return summarize(reviews)
        data: dict[str, Any] = getter(place_id)
        return SentimentSummary.of(
            data["trusted_positive"], data["trusted_negative"],
            data["excluded_predictions"], data["enough_for_ranking"],
        )  # fmt: skip

    def profile(
        self,
        place: RestaurantRecord,
        language: str,
        *,
        area: str | None,
        cuisine: str | None,
        rank: RankFacts | None = None,
        reviews: Sequence[ReviewRecord] | None = None,
    ) -> PlaceProfile:
        if reviews is None:
            reviews = self._service.get_restaurant_reviews(place.place_id)
        summary = self.summary(place.place_id, reviews)
        return PlaceProfile(
            place=place,
            sentiment=summary,
            area=area,
            cuisine=cuisine,
            reviews_in_data=len(reviews),
            written_reviews=sum(1 for r in reviews if review_text(r)),
            excerpts=pick_excerpts(reviews, summary, language),
            rank=rank,
        )

    def ranking(self, location_id: str, cuisine_id: str | None) -> dict[str, RankFacts]:
        """Ranking parts by place_id; empty if the service cannot explain itself."""
        explain = getattr(self._service, "explain_ranking", None)
        if explain is None:
            return {}
        scored = explain(location_id, cuisine_id)
        return {
            s.candidate.place_id: RankFacts(
                position=position,
                out_of=len(scored),
                score=round(s.score, 2),
                rating_part=round(s.bayesian, 2),
                sentiment_part=None if s.sentiment is None else round(s.sentiment, 2),
                used_sentiment=bool(s.used_sentiment),
            )
            for position, s in enumerate(scored, 1)
        }


def pick_excerpts(
    reviews: Sequence[ReviewRecord], summary: SentimentSummary, language: str
) -> tuple[ReviewRecord, ...]:
    """Real reviews, unshortened: up to two positive and two negative trusted ones.

    With too little trusted evidence, up to three reviews are returned as plain
    text; the interface then shows them without sentiment labels.
    """
    written = [r for r in reviews if review_text(r) and not r.is_duplicate]
    if not summary.enough:
        return tuple(written[:3])

    def preference(review: ReviewRecord) -> tuple[bool, bool]:
        text = review_text(review)
        spoken = "en" if detect_language(text).value == "en" else "ar"
        return (not 40 <= len(text) <= 320, spoken != language)

    chosen: list[ReviewRecord] = []
    for label in (SentimentLabel.POSITIVE, SentimentLabel.NEGATIVE):
        matching = [
            r
            for r in written
            if is_trusted(r.predicted_sentiment)
            and r.predicted_sentiment is not None
            and r.predicted_sentiment.label is label
            and not contradicts_stars(r)
        ]
        chosen += sorted(matching, key=preference)[:2]  # stable: newest stays first
    return tuple(chosen)
