"""Production sentiment inference with E9d reliability gating."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping

import joblib
import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from ..contracts import (
    ErrorCode,
    InvalidInputError,
    SentimentLabel,
    SentimentPrediction,
)
from .preprocessing import preprocess_text


_SENTIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_POLICY_PATH = (
    _SENTIMENT_DIR / "final_models" / "deployment_policy.json"
)
DEFAULT_MODEL_PATHS = {
    "MARBERT": _SENTIMENT_DIR / "final_models" / "MARBERT" / "model",
    "XLM-R": _SENTIMENT_DIR / "final_models" / "XLM-R" / "model",
    "TF-IDF": _SENTIMENT_DIR / "final_models" / "TF-IDF" / "model.joblib",
}
LABELS = (
    SentimentLabel.NEGATIVE,
    SentimentLabel.NEUTRAL,
    SentimentLabel.POSITIVE,
)
LABEL_VALUES = tuple(label.value for label in LABELS)


class ProductionSentimentError(RuntimeError):
    """Raised when local model inference cannot produce a prediction."""


@dataclass(frozen=True)
class ModelInference:
    label: SentimentLabel
    confidence: float
    probabilities: Mapping[SentimentLabel, float]
    model_id: str


def _path(value: os.PathLike[str] | str) -> Path:
    return Path(value)


def _verify_label_mapping(model: Any) -> None:
    raw_mapping = getattr(model.config, "id2label", {})
    mapping = {
        int(index): str(label).lower()
        for index, label in raw_mapping.items()
    }
    expected = {
        index: label.value
        for index, label in enumerate(LABELS)
    }
    if mapping != expected:
        raise ProductionSentimentError(
            "saved Transformer label mapping mismatch: "
            f"{mapping}"
        )


def _load_transformer(
    model_path: Path,
) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        local_files_only=True,
    )
    model.to(torch.device("cpu"))
    model.eval()
    _verify_label_mapping(model)
    return tokenizer, model


def _load_tfidf(model_path: Path) -> Any:
    return joblib.load(model_path)


class ModelManager:
    """Lazy local model loader with per-model caching."""

    def __init__(
        self,
        model_paths: Mapping[str, os.PathLike[str] | str] | None = None,
        transformer_loader: Callable[
            [Path],
            tuple[Any, Any],
        ] | None = None,
        tfidf_loader: Callable[[Path], Any] | None = None,
    ) -> None:
        paths = dict(DEFAULT_MODEL_PATHS if model_paths is None else model_paths)
        self.model_paths = {
            name: _path(path)
            for name, path in paths.items()
        }
        self._transformer_loader = (
            transformer_loader or _load_transformer
        )
        self._tfidf_loader = tfidf_loader or _load_tfidf
        self._transformer_cache: dict[
            str,
            tuple[Any, Any],
        ] = {}
        self._tfidf_cache: Any | None = None

    def _get_transformer(self, model_name: str) -> tuple[Any, Any]:
        if model_name in self._transformer_cache:
            return self._transformer_cache[model_name]
        path = self.model_paths.get(model_name)
        if path is None or not path.exists():
            raise ProductionSentimentError(
                f"missing {model_name} model artifact: {path}"
            )
        try:
            bundle = self._transformer_loader(path)
        except Exception as error:
            raise ProductionSentimentError(
                f"could not load {model_name} model from {path}"
            ) from error
        if not isinstance(bundle, tuple) or len(bundle) != 2:
            raise ProductionSentimentError(
                f"{model_name} loader did not return tokenizer/model"
            )
        self._transformer_cache[model_name] = bundle
        return bundle

    def _get_tfidf(self) -> Any:
        if self._tfidf_cache is not None:
            return self._tfidf_cache
        path = self.model_paths.get("TF-IDF")
        if path is None or not path.exists():
            raise ProductionSentimentError(
                f"missing TF-IDF model artifact: {path}"
            )
        try:
            model = self._tfidf_loader(path)
        except Exception as error:
            raise ProductionSentimentError(
                f"could not load TF-IDF model from {path}"
            ) from error
        self._tfidf_cache = model
        return model

    def predict_transformer(
        self,
        text_final: str,
        language: str,
    ) -> ModelInference:
        model_name = "MARBERT" if language == "ar" else "XLM-R"
        tokenizer, model = self._get_transformer(model_name)
        try:
            encoded = tokenizer(
                text_final,
                return_tensors="pt",
                truncation=True,
                max_length=128,
            )
            encoded = {
                key: value.to(torch.device("cpu"))
                for key, value in encoded.items()
            }
            with torch.inference_mode():
                logits = model(**encoded).logits
            probabilities = (
                torch.softmax(logits.float(), dim=-1)[0]
                .cpu()
                .numpy()
            )
        except Exception as error:
            raise ProductionSentimentError(
                f"{model_name} inference failed"
            ) from error

        raw_mapping = getattr(model.config, "id2label", {})
        mapping = {
            int(index): str(label).lower()
            for index, label in raw_mapping.items()
        }
        if set(mapping.values()) != set(LABEL_VALUES):
            raise ProductionSentimentError(
                f"{model_name} label mapping is invalid"
            )
        index = int(np.argmax(probabilities))
        label = SentimentLabel(mapping[index])
        probability_mapping = {
            SentimentLabel(mapping[class_index]): float(
                probabilities[class_index]
            )
            for class_index in range(len(probabilities))
        }
        return ModelInference(
            label=label,
            confidence=float(probabilities[index]),
            probabilities=probability_mapping,
            model_id=model_name,
        )

    def predict_tfidf(self, text_final: str) -> ModelInference:
        model = self._get_tfidf()
        try:
            prediction = model.predict([text_final])[0]
            probability_values = model.predict_proba([text_final])[0]
            classes = tuple(str(value) for value in model.classes_)
        except Exception as error:
            raise ProductionSentimentError(
                "TF-IDF inference failed"
            ) from error
        if set(classes) != set(LABEL_VALUES):
            raise ProductionSentimentError(
                "TF-IDF classifier classes do not match labels"
            )
        label = SentimentLabel(str(prediction))
        probability_mapping = {
            SentimentLabel(classes[index]): float(
                probability_values[index]
            )
            for index in range(len(classes))
        }
        return ModelInference(
            label=label,
            confidence=float(
                probability_mapping[label]
            ),
            probabilities=probability_mapping,
            model_id="TF-IDF",
        )


class ProductionSentimentService:
    """Public sentiment service with E9d reliability gate."""

    def __init__(
        self,
        model_manager: ModelManager | None = None,
        policy_path: os.PathLike[str] | str | None = None,
        preprocess_fn: Callable[
            [str],
            Any,
        ] = preprocess_text,
    ) -> None:
        self.model_manager = model_manager or ModelManager()
        path = _path(policy_path or DEFAULT_POLICY_PATH)
        try:
            self.policy = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ProductionSentimentError(
                f"could not read deployment policy: {path}"
            ) from error
        self.preprocess_fn = preprocess_fn

    def _validate_text(self, text: str) -> None:
        if not isinstance(text, str):
            raise InvalidInputError(
                ErrorCode.INVALID_INPUT,
                "text must be a string",
                field="text",
            )
        if not text.strip():
            raise InvalidInputError(
                ErrorCode.EMPTY_TEXT,
                "text must be non-empty",
                field="text",
            )

    def _gate_prediction(
        self,
        primary: ModelInference,
        verifier: ModelInference,
    ) -> bool:
        accepted_labels = {
            SentimentLabel(label)
            for label in self.policy["accepted_labels"]
        }
        threshold = float(self.policy["confidence_threshold"])
        require_agreement = bool(
            self.policy["require_model_agreement"]
        )
        agreement = primary.label == verifier.label
        if primary.label == SentimentLabel.NEUTRAL:
            return False
        return (
            primary.label in accepted_labels
            and primary.confidence >= threshold
            and (agreement or not require_agreement)
        )

    def predict_sentiment(self, text: str) -> SentimentPrediction:
        self._validate_text(text)
        processed = self.preprocess_fn(text)
        return self.predict_preprocessed(
            processed.text_final,
            processed.language,
            input_text=text,
        )

    def predict_preprocessed(
        self,
        text_final: str,
        language: str,
        *,
        input_text: str | None = None,
    ) -> SentimentPrediction:
        self._validate_text(text_final)

        text = input_text if input_text is not None else text_final

        primary_error: Exception | None = None
        verifier_error: Exception | None = None
        primary: ModelInference | None = None
        verifier: ModelInference | None = None
        try:
            primary = self.model_manager.predict_transformer(
                text_final,
                language,
            )
        except Exception as error:
            primary_error = error
        try:
            verifier = self.model_manager.predict_tfidf(text_final)
        except Exception as error:
            verifier_error = error

        if primary is None and verifier is None:
            raise ProductionSentimentError(
                "both Transformer and TF-IDF inference failed"
            ) from (
                primary_error
                if primary_error is not None
                else verifier_error
            )

        if primary is None:
            assert verifier is not None
            return SentimentPrediction(
                input_text=text,
                label=verifier.label,
                confidence=verifier.confidence,
                uncertain=True,
                probabilities=verifier.probabilities,
                model_id=verifier.model_id,
                preprocessed_text=text_final,
            )

        if verifier is None:
            return SentimentPrediction(
                input_text=text,
                label=primary.label,
                confidence=primary.confidence,
                uncertain=True,
                probabilities=primary.probabilities,
                model_id=primary.model_id,
                preprocessed_text=text_final,
            )

        eligible = self._gate_prediction(primary, verifier)
        return SentimentPrediction(
            input_text=text,
            label=primary.label,
            confidence=primary.confidence,
            uncertain=not eligible,
            probabilities=primary.probabilities,
            model_id=f"{primary.model_id}+TF-IDF",
            preprocessed_text=text_final,
        )

    def predict_batch(
        self,
        texts: Sequence[str],
    ) -> tuple[SentimentPrediction, ...]:
        if isinstance(texts, str) or not isinstance(texts, Sequence):
            raise InvalidInputError(
                ErrorCode.INVALID_INPUT,
                "texts must be a sequence of strings",
                field="texts",
            )
        return tuple(self.predict_sentiment(text) for text in texts)


_production_service = ProductionSentimentService()


def predict_sentiment(text: str) -> SentimentPrediction:
    return _production_service.predict_sentiment(text)


def predict_batch(
    texts: Sequence[str],
) -> tuple[SentimentPrediction, ...]:
    return _production_service.predict_batch(texts)


__all__ = [
    "ModelInference",
    "ModelManager",
    "ProductionSentimentError",
    "ProductionSentimentService",
    "predict_batch",
    "predict_sentiment",
]
