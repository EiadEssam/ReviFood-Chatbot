"""Model abstraction: register any number of models, route between them."""

from .gateway import (
    AttemptOutcome,
    ModelGateway,
    NoModelAvailableError,
    RouteTrace,
    RoutedResult,
    collect_traces,
)
from .manifest import BuildContext, ManifestError, load_manifest, register_entries
from .registry import ModelRegistry, ModelSpec, Task
from .router import PriorityRouter, RouteContext, RouteDecision, Router

__all__ = [
    "AttemptOutcome",
    "BuildContext",
    "ManifestError",
    "ModelGateway",
    "ModelRegistry",
    "ModelSpec",
    "NoModelAvailableError",
    "PriorityRouter",
    "RouteContext",
    "RouteDecision",
    "RouteTrace",
    "RoutedResult",
    "Router",
    "Task",
    "collect_traces",
    "load_manifest",
    "register_entries",
]
