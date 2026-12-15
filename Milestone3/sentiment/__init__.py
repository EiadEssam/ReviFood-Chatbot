"""Public sentiment interface owned by Yassin."""

from __future__ import annotations

from typing import Sequence

from ..contracts import SentimentPrediction, SentimentService


def predict_sentiment(text: str) -> SentimentPrediction:
    raise NotImplementedError(
        "Yassin owns the sentiment implementation; use the shared mock fixture "
        "until feature/sentiment is integrated."
    )


def predict_batch(
    texts: Sequence[str],
) -> tuple[SentimentPrediction, ...]:
    raise NotImplementedError(
        "Yassin owns the sentiment implementation; use the shared mock fixture "
        "until feature/sentiment is integrated."
    )


__all__ = ["SentimentService", "predict_sentiment", "predict_batch"]
