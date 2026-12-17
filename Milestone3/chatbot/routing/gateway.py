"""Runs the routed models in order, with fallback and an auditable trace."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Generic, Iterator, Mapping, TypeVar

from ...contracts import InvalidInputError
from .registry import ModelRegistry
from .router import PriorityRouter, RouteContext, RouteDecision, Router

logger = logging.getLogger(__name__)
T = TypeVar("T")


class NoModelAvailableError(RuntimeError):
    """No registered model could serve the task."""


@dataclass(frozen=True)
class AttemptOutcome:
    model_id: str
    outcome: str  # "used", "passed", "unavailable", "failed"
    milliseconds: float
    detail: str = ""


@dataclass(frozen=True)
class RouteTrace:
    task: str
    language: str | None
    reason: str
    attempts: tuple[AttemptOutcome, ...]
    chosen: str | None


@dataclass(frozen=True)
class RoutedResult(Generic[T]):
    value: T
    model_id: str
    trace: RouteTrace


# A context variable keeps traces of concurrent user sessions apart.
_collector: ContextVar[list[RouteTrace] | None] = ContextVar(
    "revifood_route_traces", default=None
)


@contextmanager
def collect_traces() -> Iterator[list[RouteTrace]]:
    """Collect every routing decision made inside the block."""
    traces: list[RouteTrace] = []
    token = _collector.set(traces)
    try:
        yield traces
    finally:
        _collector.reset(token)


class ModelGateway:
    def __init__(
        self,
        registry: ModelRegistry,
        router: Router | None = None,
        task_routers: Mapping[str, Router] | None = None,
    ) -> None:
        self.registry = registry
        self._default = router or PriorityRouter()
        self._task_routers = dict(task_routers or {})

    def set_router(self, router: Router, task: str | None = None) -> None:
        """Replace the routing policy globally, or for one task."""
        if task is None:
            self._default = router
        else:
            self._task_routers[task] = router

    def run(
        self,
        context: RouteContext,
        invoke: Callable[[Any], T],
        *,
        accept: Callable[[T], bool] | None = None,
    ) -> RoutedResult[T]:
        """Try models in routed order until one gives an acceptable answer.

        ``invoke`` calls the model and validates its output; raising means the
        model failed and the next one is tried. ``accept`` may decline a valid
        but unhelpful answer (for example, intent "unknown") so that another
        model gets a chance; the first valid answer is kept if all decline.
        """
        decision = self._decide(context)
        attempts: list[AttemptOutcome] = []
        kept: tuple[str, T] | None = None
        for model_id in decision.model_ids:
            start = time.perf_counter()

            def record(outcome: str, detail: str = "") -> None:
                elapsed = (time.perf_counter() - start) * 1000
                attempts.append(AttemptOutcome(model_id, outcome, elapsed, detail))

            try:
                model = self.registry.load(model_id)
            except Exception as exc:  # a missing model must never stop the chat
                logger.warning("Model %s unavailable: %s", model_id, exc)
                record("unavailable", type(exc).__name__)
                continue
            try:
                value = invoke(model)
            except InvalidInputError:
                raise  # the caller's input is wrong; another model cannot help
            except Exception as exc:
                outcome = (
                    "unavailable" if isinstance(exc, NotImplementedError) else "failed"
                )
                logger.warning("Model %s %s: %s", model_id, outcome, exc)
                record(outcome, type(exc).__name__)
                continue
            if accept is None or accept(value):
                record("used")
                return self._finish(context, decision, attempts, model_id, value)
            record("passed")
            if kept is None:
                kept = (model_id, value)
        if kept is not None:
            return self._finish(context, decision, attempts, *kept)
        self._emit(context, decision, attempts, None)
        raise NoModelAvailableError(f"No model available for task '{context.task}'")

    def _decide(self, context: RouteContext) -> RouteDecision:
        candidates = self.registry.candidates(context.task)
        known = {spec.model_id for spec in candidates}
        router = self._task_routers.get(context.task, self._default)
        try:
            decision = router.select(context, candidates)
            ids = tuple(dict.fromkeys(i for i in decision.model_ids if i in known))
            if ids or not known:
                return RouteDecision(ids, decision.reason)
            note = "router chose no registered model"
        except Exception as exc:
            logger.warning("Router failed for %s: %s", context.task, exc)
            note = f"router failed ({type(exc).__name__})"
        fallback = PriorityRouter().select(context, candidates)
        return RouteDecision(
            fallback.model_ids, f"{note}; default policy: {fallback.reason}"
        )

    def _finish(
        self,
        context: RouteContext,
        decision: RouteDecision,
        attempts: list[AttemptOutcome],
        model_id: str,
        value: T,
    ) -> RoutedResult[T]:
        trace = self._emit(context, decision, attempts, model_id)
        return RoutedResult(value, model_id, trace)

    @staticmethod
    def _emit(
        context: RouteContext,
        decision: RouteDecision,
        attempts: list[AttemptOutcome],
        chosen: str | None,
    ) -> RouteTrace:
        trace = RouteTrace(
            context.task, context.language, decision.reason, tuple(attempts), chosen
        )
        collector = _collector.get()
        if collector is not None:
            collector.append(trace)
        return trace
