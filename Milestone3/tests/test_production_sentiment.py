"""Unit tests for production sentiment inference."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from Milestone3 import sentiment
from Milestone3.sentiment import production
from Milestone3.contracts import (
    ErrorCode,
    InvalidInputError,
    SentimentLabel,
    SentimentPrediction,
    SentimentService,
)
from Milestone3.sentiment.preprocessing import preprocess_text
from Milestone3.sentiment.production import (
    ModelInference,
    ModelManager,
    ProductionSentimentError,
    ProductionSentimentService,
)


class FakeManager:
    def __init__(
        self,
        primary: ModelInference | None = None,
        verifier: ModelInference | None = None,
        primary_error: Exception | None = None,
        verifier_error: Exception | None = None,
    ) -> None:
        self.primary = primary
        self.verifier = verifier
        self.primary_error = primary_error
        self.verifier_error = verifier_error
        self.primary_calls: list[tuple[str, str]] = []
        self.verifier_calls: list[str] = []

    def predict_transformer(
        self,
        text_final: str,
        language: str,
    ) -> ModelInference:
        self.primary_calls.append((text_final, language))
        if self.primary_error is not None:
            raise self.primary_error
        assert self.primary is not None
        return self.primary

    def predict_tfidf(self, text_final: str) -> ModelInference:
        self.verifier_calls.append(text_final)
        if self.verifier_error is not None:
            raise self.verifier_error
        assert self.verifier is not None
        return self.verifier


def inference(
    label: SentimentLabel,
    confidence: float,
    model_id: str,
) -> ModelInference:
    probabilities = {
        SentimentLabel.NEGATIVE: 0.01,
        SentimentLabel.NEUTRAL: 0.01,
        SentimentLabel.POSITIVE: 0.01,
    }
    probabilities[label] = confidence
    return ModelInference(
        label=label,
        confidence=confidence,
        probabilities=probabilities,
        model_id=model_id,
    )


class ProductionSentimentTest(unittest.TestCase):
    def service(
        self,
        manager: FakeManager,
    ) -> ProductionSentimentService:
        return ProductionSentimentService(
            model_manager=manager,
            preprocess_fn=preprocess_text,
        )

    def test_arabic_routes_to_marbert(self) -> None:
        manager = FakeManager(
            inference(SentimentLabel.POSITIVE, 0.99, "MARBERT"),
            inference(SentimentLabel.POSITIVE, 0.90, "TF-IDF"),
        )
        prediction = self.service(manager).predict_sentiment("الاكل ممتاز")
        self.assertEqual(manager.primary_calls[0][1], "ar")
        self.assertEqual(prediction.label, SentimentLabel.POSITIVE)
        self.assertFalse(prediction.uncertain)

    def test_english_mixed_and_arabizi_route_to_xlm_r(self) -> None:
        cases = (
            ("good food", "en"),
            ("good طعام", "mixed"),
            ("7elw yasta", "arabizi"),
        )
        for text, language in cases:
            manager = FakeManager(
                inference(SentimentLabel.POSITIVE, 0.99, "XLM-R"),
                inference(SentimentLabel.POSITIVE, 0.90, "TF-IDF"),
            )
            self.service(manager).predict_sentiment(text)
            self.assertEqual(manager.primary_calls[0][1], language)

    def test_positive_negative_exact_threshold_and_below_threshold(self) -> None:
        for label in (
            SentimentLabel.POSITIVE,
            SentimentLabel.NEGATIVE,
        ):
            exact = FakeManager(
                inference(label, 0.97, "XLM-R"),
                inference(label, 0.90, "TF-IDF"),
            )
            self.assertFalse(
                self.service(exact).predict_sentiment("good").uncertain
            )
            below = FakeManager(
                inference(label, 0.969, "XLM-R"),
                inference(label, 0.90, "TF-IDF"),
            )
            self.assertTrue(
                self.service(below).predict_sentiment("good").uncertain
            )

    def test_neutral_is_preserved_and_disagreement_is_uncertain(self) -> None:
        neutral = FakeManager(
            inference(SentimentLabel.NEUTRAL, 0.99, "MARBERT"),
            inference(SentimentLabel.NEUTRAL, 0.90, "TF-IDF"),
        )
        prediction = self.service(neutral).predict_sentiment("متوسط")
        self.assertEqual(prediction.label, SentimentLabel.NEUTRAL)
        self.assertTrue(prediction.uncertain)

        disagreement = FakeManager(
            inference(SentimentLabel.POSITIVE, 0.99, "XLM-R"),
            inference(SentimentLabel.NEGATIVE, 0.90, "TF-IDF"),
        )
        prediction = self.service(disagreement).predict_sentiment("good")
        self.assertEqual(prediction.label, SentimentLabel.POSITIVE)
        self.assertTrue(prediction.uncertain)

    def test_model_failures_are_explicit_and_uncertain(self) -> None:
        primary_failure = FakeManager(
            verifier=inference(
                SentimentLabel.NEGATIVE,
                0.90,
                "TF-IDF",
            ),
            primary_error=RuntimeError("primary failed"),
        )
        prediction = self.service(primary_failure).predict_sentiment("good")
        self.assertEqual(prediction.label, SentimentLabel.NEGATIVE)
        self.assertTrue(prediction.uncertain)
        self.assertEqual(prediction.model_id, "TF-IDF")

        verifier_failure = FakeManager(
            primary=inference(
                SentimentLabel.POSITIVE,
                0.99,
                "XLM-R",
            ),
            verifier_error=RuntimeError("verifier failed"),
        )
        prediction = self.service(verifier_failure).predict_sentiment("good")
        self.assertEqual(prediction.label, SentimentLabel.POSITIVE)
        self.assertTrue(prediction.uncertain)

        both_failure = FakeManager(
            primary_error=RuntimeError("primary failed"),
            verifier_error=RuntimeError("verifier failed"),
        )
        with self.assertRaises(ProductionSentimentError):
            self.service(both_failure).predict_sentiment("good")

    def test_missing_model_artifact_and_inference_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing"
            manager = ModelManager(
                model_paths={
                    "MARBERT": missing,
                    "XLM-R": missing,
                    "TF-IDF": missing,
                }
            )
            with self.assertRaises(ProductionSentimentError):
                manager.predict_tfidf("good")

        class BrokenTokenizer:
            def __call__(self, *args, **kwargs):
                raise RuntimeError("tokenizer failed")

        class BrokenModel:
            config = type(
                "Config",
                (),
                {"id2label": {0: "negative", 1: "neutral", 2: "positive"}},
            )()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model"
            path.mkdir()
            manager = ModelManager(
                model_paths={
                    "MARBERT": path,
                    "XLM-R": path,
                    "TF-IDF": path,
                },
                transformer_loader=lambda _path: (
                    BrokenTokenizer(),
                    BrokenModel(),
                ),
            )
            with self.assertRaises(ProductionSentimentError):
                manager.predict_transformer("good", "en")

    def test_invalid_input_and_batch_order(self) -> None:
        manager = FakeManager(
            inference(SentimentLabel.POSITIVE, 0.99, "XLM-R"),
            inference(SentimentLabel.POSITIVE, 0.90, "TF-IDF"),
        )
        service = self.service(manager)
        for value in (None, 123, "", "   "):
            with self.assertRaises(InvalidInputError):
                service.predict_sentiment(value)
        with self.assertRaises(InvalidInputError):
            service.predict_batch("good")

        predictions = service.predict_batch(["good", "nice"])
        self.assertEqual(len(predictions), 2)
        self.assertEqual(
            [prediction.input_text for prediction in predictions],
            ["good", "nice"],
        )

    def test_model_cache_and_tfidf_classes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model"
            path.mkdir()
            load_count = {"count": 0}

            def loader(_path):
                load_count["count"] += 1
                return object(), object()

            manager = ModelManager(
                model_paths={
                    "MARBERT": path,
                    "XLM-R": path,
                    "TF-IDF": path,
                },
                transformer_loader=loader,
            )
            manager._get_transformer("MARBERT")
            manager._get_transformer("MARBERT")
            self.assertEqual(load_count["count"], 1)

            class FakePipeline:
                classes_ = ["negative", "neutral", "positive"]

                def predict(self, texts):
                    return ["positive"]

                def predict_proba(self, texts):
                    return [[0.05, 0.10, 0.85]]

            manager = ModelManager(
                model_paths={
                    "MARBERT": path,
                    "XLM-R": path,
                    "TF-IDF": path,
                },
                tfidf_loader=lambda _path: FakePipeline(),
            )
            inference_result = manager.predict_tfidf("good")
            self.assertEqual(
                inference_result.label,
                SentimentLabel.POSITIVE,
            )
            self.assertEqual(
                inference_result.probabilities[
                    SentimentLabel.POSITIVE
                ],
                0.85,
            )

    def test_shared_contract_and_public_batch_order(self) -> None:
        self.assertIsInstance(
            ProductionSentimentService(),
            SentimentService,
        )

        class FakePublicService:
            def predict_sentiment(self, text):
                return SentimentPrediction(
                    input_text=text,
                    label=SentimentLabel.POSITIVE,
                )

            def predict_batch(self, texts):
                return tuple(
                    self.predict_sentiment(text) for text in texts
                )

        fake = FakePublicService()
        with patch.object(production, "_production_service", fake):
            predictions = sentiment.predict_batch(["first", "second"])
        self.assertEqual(
            [prediction.input_text for prediction in predictions],
            ["first", "second"],
        )


if __name__ == "__main__":
    unittest.main()
