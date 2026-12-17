"""Routing policies. A router only *orders* candidates; the gateway runs them."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from .registry import ModelSpec


@dataclass(frozen=True)
class RouteContext:
    """What a routing decision may depend on."""

    task: str
    text: str = ""
    language: str | None = None
    attributes: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RouteDecision:
    model_ids: tuple[str, ...]  # best first; the rest are fallbacks
    reason: str = ""


@runtime_checkable
class Router(Protocol):
    """Implement this one method to plug in any policy, including a learned one."""

    def select(
        self, context: RouteContext, candidates: Sequence[ModelSpec]
    ) -> RouteDecision: ...


class PriorityRouter:
    """Default policy: language specialists first, then generalists, by priority."""

    def select(
        self, context: RouteContext, candidates: Sequence[ModelSpec]
    ) -> RouteDecision:
        eligible = [spec for spec in candidates if spec.supports(context.language)]
        ordered = sorted(
            eligible, key=lambda spec: (not spec.languages, -spec.priority)
        )
        return RouteDecision(
            tuple(spec.model_id for spec in ordered),
            f"language={context.language or 'any'}: specialists, then priority",
        )
