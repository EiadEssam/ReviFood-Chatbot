"""Task services backed by the gateway.

Each class looks like a single model to its caller, whatever number of models
sits behind it, and rejects malformed output so that a faulty model causes a
fallback instead of a wrong answer.
"""

from __future__ import annotations

from typing import Sequence

from ...contracts import (
    ConversationState,
    ErrorCode,
    IntentName,
    InvalidInputError,
    NLUResult,
    SentimentLabel,
    SentimentPrediction,
)
from ..catalog import Catalog
from ..nlu.text import detect_language
from .gateway import ModelGateway
from .registry import Task
from .router import RouteContext


class InvalidModelOutputError(ValueError):
    """A model broke the shared contract; the gateway tries the next one."""


class RoutedNLU:
    """``understand_query`` over every registered "nlu" model."""

    def __init__(self, gateway: ModelGateway, catalog: Catalog) -> None:
        self._gateway = gateway
        self._catalog = catalog

    def understand_query(
        self, message: str, conversation_state: ConversationState
    ) -> NLUResult:
        context = RouteContext(
            Task.NLU,
            text=message,
            language=detect_language(message).value,
            attributes={"turn_count": conversation_state.turn_count},
        )
        return self._gateway.run(
            context,
            lambda model: self._checked(
                model.understand_query(message, conversation_state)
            ),
            accept=lambda result: result.intent is not IntentName.UNKNOWN,
        ).value

    def _checked(self, result: NLUResult) -> NLUResult:
        if not isinstance(result, NLUResult) or not isinstance(
            result.intent, IntentName
        ):
            raise InvalidModelOutputError("expected an NLUResult")
        if result.location_id and not self._catalog.has_location(result.location_id):
            raise InvalidModelOutputError(f"unknown location {result.location_id}")
        if result.cuisine_id and not self._catalog.has_cuisine(result.cuisine_id):
            raise InvalidModelOutputError(f"unknown cuisine {result.cuisine_id}")
        return result


class RoutedSentiment:
    """Implements the shared ``SentimentService`` over any number of models."""

    def __init__(self, gateway: ModelGateway) -> None:
        self._gateway = gateway

    def predict_sentiment(self, text: str) -> SentimentPrediction:
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: Sequence[str]) -> tuple[SentimentPrediction, ...]:
        """Group texts by language, route each group, and keep the input order."""
        if isinstance(texts, str):
            raise InvalidInputError(
                ErrorCode.INVALID_INPUT, "texts must be a sequence", field="texts"
            )
        groups: dict[str, list[int]] = {}
        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise InvalidInputError(
                    ErrorCode.EMPTY_TEXT, "text must not be empty", field="texts"
                )
            groups.setdefault(detect_language(text).value, []).append(index)
        results: list[SentimentPrediction | None] = [None] * len(texts)
        for language, indexes in groups.items():
            batch = [texts[i] for i in indexes]  # raw text, never preprocessed here
            context = RouteContext(
                Task.SENTIMENT,
                text=batch[0],
                language=language,
                attributes={"batch_size": len(batch)},
            )
            predictions = self._gateway.run(
                context, lambda model, b=batch: self._checked(model.predict_batch(b), b)
            ).value
            for index, prediction in zip(indexes, predictions):
                results[index] = prediction
        return tuple(results)  # type: ignore[arg-type]

    @staticmethod
    def _checked(
        predictions: Sequence[SentimentPrediction], batch: Sequence[str]
    ) -> tuple[SentimentPrediction, ...]:
        predictions = tuple(predictions)
        if len(predictions) != len(batch):
            raise InvalidModelOutputError("one prediction per text is required")
        for prediction in predictions:
            if not isinstance(prediction, SentimentPrediction) or not isinstance(
                prediction.label, SentimentLabel
            ):
                raise InvalidModelOutputError("expected SentimentPrediction items")
        return predictions
