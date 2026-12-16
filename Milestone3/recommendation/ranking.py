"""Restaurant ranking for REVI_FOOD.

Three methods, so they can be compared (Phase 6):

``raw``
    The Google rating (``total_score``) as it is.
``bayesian``
    The Google rating pulled towards the average rating of all recommendable
    restaurants, more strongly when a place has few ratings::

        bayes = (v * R + m * C) / (v + m)

    v = number of Google ratings, R = Google rating, m = ``prior_ratings``,
    C = a cautious prior: the 25th-percentile rating of the recommendable
    restaurants (4.0 in the current data). A 5.0 from 4 ratings no longer
    beats a 4.6 from 2,000, and a place with few ratings must earn its spot:
    with the plain mean (4.27) as prior, a 3.6 from 8 ratings was lifted
    above a 4.2 from 644 ratings.
``hybrid`` (default)
    The Bayesian rating adjusted by review sentiment from the sentiment module.
    Only *trusted* predictions are used: positive or negative with
    ``is_uncertain = 0`` (sentiment team rule). Neutral and uncertain
    predictions are ignored. With at least ``min_trusted`` trusted reviews::

        p0        = (bayes - 1) / 4                        # positive share the rating implies
        p         = (positive + k * p0) / (trusted + k)    # observed share, smoothed towards p0
        sentiment = 1 + 4 * p                              # back on the 1-5 rating scale
        score     = (1 - w) * bayes + w * sentiment        # w = sentiment_weight

    k = ``sentiment_prior_reviews``. Smoothing towards the place's own rating
    (not towards 50%) means sentiment only moves a score when the reviews
    disagree with the rating: mostly positive reviews raise it, negative ones
    lower it. With fewer trusted reviews the score is the Bayesian rating
    alone, so the original rating decides (sentiment team rule: fall back to
    the original rating when reliable sentiment is insufficient).

Ties are broken by more Google ratings, then title, then place_id, so the
order is always the same.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

METHODS = ("raw", "bayesian", "hybrid")


@dataclass(frozen=True)
class RankingConfig:
    method: str = "hybrid"
    prior_ratings: int = 100        # m: about the median number of Google ratings (134)
    sentiment_weight: float = 0.3   # w: share of the score that comes from sentiment
    min_trusted: int = 3            # trusted reviews needed before sentiment is used
    prior_quantile: float = 0.25    # C: this quantile of the recommendable ratings
    sentiment_prior_reviews: float = 2.0  # k: pseudo-reviews pulling p towards the rating

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if self.prior_ratings < 0:
            raise ValueError("prior_ratings must be >= 0")
        if not 0.0 <= self.sentiment_weight <= 1.0:
            raise ValueError("sentiment_weight must be between 0 and 1")
        if not 0.0 <= self.prior_quantile <= 1.0:
            raise ValueError("prior_quantile must be between 0 and 1")
        if self.sentiment_prior_reviews < 0:
            raise ValueError("sentiment_prior_reviews must be >= 0")
        if self.min_trusted < 1:
            raise ValueError("min_trusted must be >= 1")


DEFAULT_CONFIG = RankingConfig()


@dataclass(frozen=True)
class Candidate:
    """What the ranking needs to know about one restaurant."""
    place_id: str
    title: str
    total_score: float
    reviews_count: int
    trusted_positive: int = 0
    trusted_negative: int = 0


@dataclass(frozen=True)
class ScoredCandidate:
    candidate: Candidate
    score: float
    bayesian: float
    sentiment: Optional[float]   # None when sentiment was not used
    used_sentiment: bool

    @property
    def trusted_reviews(self) -> int:
        return self.candidate.trusted_positive + self.candidate.trusted_negative


def prior_rating(ratings: Iterable[float], quantile: float = DEFAULT_CONFIG.prior_quantile) -> float:
    """C: the given quantile of the Google ratings (nearest rank, no interpolation)."""
    values = sorted(r for r in ratings if r is not None)
    if not values:
        return 0.0
    return values[min(len(values) - 1, int(len(values) * quantile))]


def bayesian_rating(rating: float, count: int, prior: float, prior_ratings: int) -> float:
    if count + prior_ratings == 0:
        return rating
    return (count * rating + prior_ratings * prior) / (count + prior_ratings)


def sentiment_score(positive: int, negative: int, rating: float, prior_reviews: float) -> float:
    """Share of positive trusted reviews, smoothed towards the share the rating
    implies, on the 1-5 scale."""
    implied = min(1.0, max(0.0, (rating - 1.0) / 4.0))
    trusted = positive + negative
    if trusted + prior_reviews == 0:
        return rating
    share = (positive + prior_reviews * implied) / (trusted + prior_reviews)
    return 1.0 + 4.0 * share


def score(candidate: Candidate, prior: float,
          config: RankingConfig = DEFAULT_CONFIG) -> ScoredCandidate:
    bayes = bayesian_rating(candidate.total_score, candidate.reviews_count, prior,
                            config.prior_ratings)
    if config.method == "raw":
        return ScoredCandidate(candidate, candidate.total_score, bayes, None, False)
    if config.method == "bayesian":
        return ScoredCandidate(candidate, bayes, bayes, None, False)
    trusted = candidate.trusted_positive + candidate.trusted_negative
    if trusted < config.min_trusted or config.sentiment_weight == 0:
        return ScoredCandidate(candidate, bayes, bayes, None, False)
    senti = sentiment_score(candidate.trusted_positive, candidate.trusted_negative, bayes,
                            config.sentiment_prior_reviews)
    w = config.sentiment_weight
    return ScoredCandidate(candidate, (1 - w) * bayes + w * senti, bayes, senti, True)


def rank(candidates: Sequence[Candidate], prior: float,
         config: RankingConfig = DEFAULT_CONFIG) -> list[ScoredCandidate]:
    """Score and sort, best first, with a fixed tie order."""
    scored = [score(c, prior, config) for c in candidates]
    scored.sort(key=lambda s: (-round(s.score, 9), -s.candidate.reviews_count,
                               s.candidate.title.casefold(), s.candidate.place_id))
    return scored
