"""Registry of interchangeable models, grouped by the task they perform.

The chatbot never names a concrete model. It asks for a *task* ("nlu",
"sentiment", "response", or any new string) and the router picks which
registered model serves the call. Zero, one, or many models may exist per task.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Callable


class Task:
    """Task names used today. A task is a plain string, so new ones need no edit here."""

    NLU = "nlu"
    SENTIMENT = "sentiment"
    RESPONSE = "response"


@dataclass(frozen=True)
class ModelSpec:
    """Everything the router may know about a model without loading it."""

    model_id: str
    task: str
    loader: Callable[[], Any]
    languages: frozenset[str] = frozenset()  # empty means every language
    priority: int = 0  # higher is tried first
    tags: frozenset[str] = frozenset()  # free-form hints for custom routers
    owner: str = ""
    description: str = ""
    is_mock: bool = False

    def supports(self, language: str | None) -> bool:
        return not self.languages or language is None or language in self.languages


class ModelRegistry:
    """Holds model specs and loads each model once, on first use."""

    def __init__(self, *, allow_mocks: bool = False) -> None:
        self._allow_mocks = allow_mocks
        self._specs: dict[str, ModelSpec] = {}
        self._instances: dict[str, Any] = {}
        self._lock = threading.RLock()

    def register(self, spec: ModelSpec) -> None:
        if not spec.model_id or not spec.task:
            raise ValueError("model_id and task are required")
        if spec.is_mock and not self._allow_mocks:
            raise ValueError(
                f"Mock model '{spec.model_id}' cannot be registered in real mode"
            )
        with self._lock:
            if spec.model_id in self._specs:
                raise ValueError(f"Duplicate model_id '{spec.model_id}'")
            self._specs[spec.model_id] = spec

    def unregister(self, model_id: str) -> None:
        with self._lock:
            self._specs.pop(model_id, None)
            self._instances.pop(model_id, None)

    def candidates(self, task: str) -> tuple[ModelSpec, ...]:
        return tuple(spec for spec in self._specs.values() if spec.task == task)

    def specs(self) -> tuple[ModelSpec, ...]:
        return tuple(self._specs.values())

    def is_loaded(self, model_id: str) -> bool:
        return model_id in self._instances

    def load(self, model_id: str) -> Any:
        """Return the model, loading it on first use. A failed load is retried next time."""
        with self._lock:
            if model_id not in self._instances:
                self._instances[model_id] = self._specs[model_id].loader()
            return self._instances[model_id]
