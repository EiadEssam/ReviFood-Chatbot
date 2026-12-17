"""Composition root: the only place that knows which implementations are used."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..contracts import RecommendationService
from .catalog import Catalog
from .engine import ChatbotEngine
from .responses import RoutedResponder
from .routing import (
    BuildContext,
    ModelGateway,
    ModelRegistry,
    load_manifest,
    register_entries,
)
from .routing.services import RoutedNLU, RoutedSentiment

Mode = Literal["mock", "real"]
DEFAULT_MANIFEST = Path(__file__).parent / "config" / "models.json"
MANIFEST_VARIABLE = "REVIFOOD_MODELS"
NLU_VARIABLE = "REVIFOOD_NLU"


class BackendNotReadyError(NotImplementedError):
    """Real mode was requested before the recommendation module was integrated."""


@dataclass(frozen=True)
class Application:
    mode: Mode
    engine: ChatbotEngine
    gateway: ModelGateway

    @property
    def registry(self) -> ModelRegistry:
        return self.gateway.registry


def create_application(
    mode: Mode = "real",
    *,
    recommendation: RecommendationService | None = None,
    manifest: str | Path | None = None,
) -> Application:
    """Build a ready chatbot.

    Real mode never falls back to mock data: if the recommendation module is
    missing, this raises ``BackendNotReadyError`` instead.
    """
    if mode not in ("mock", "real"):
        raise ValueError("mode must be 'mock' or 'real'")
    if recommendation is None:
        recommendation = _default_recommendation(mode)
    catalog = Catalog(recommendation)
    try:
        catalog.locations()
    except NotImplementedError as exc:
        raise BackendNotReadyError(
            "The recommendation module is not integrated yet. "
            "Use mock mode until feature/recommendation is merged."
        ) from exc

    registry = ModelRegistry(allow_mocks=mode == "mock")
    context = BuildContext(mode=mode, catalog=catalog)
    path = manifest or os.environ.get(MANIFEST_VARIABLE) or DEFAULT_MANIFEST
    register_entries(registry, load_manifest(path), context)

    gateway = ModelGateway(registry)
    engine = ChatbotEngine(
        recommendation=recommendation,
        nlu=RoutedNLU(gateway, catalog),
        responder=RoutedResponder(gateway),
        sentiment=RoutedSentiment(gateway),
        catalog=catalog,
    )
    # Explicit opt-in keeps old research runners and mock mode unchanged.
    nlu_mode = os.environ.get(NLU_VARIABLE, "rules").strip().lower()
    if nlu_mode not in ("rules", "e4c"):
        raise ValueError(f"{NLU_VARIABLE} must be 'rules' or 'e4c'")
    if mode == "real" and nlu_mode == "e4c":
        from .nlu.runtime import RuntimeSemanticRepair

        engine.semantic_parser = RuntimeSemanticRepair(catalog)
    return Application(mode, engine, gateway)


def _default_recommendation(mode: Mode) -> RecommendationService:
    if mode == "mock":
        from .adapters.mock import DemoRecommendationService

        return DemoRecommendationService()
    from .. import recommendation
    from .adapters.modules import RecommendationModule

    # The service object also offers sentiment summaries and ranking explanations.
    get_service = getattr(recommendation, "get_service", None)
    return get_service() if get_service else RecommendationModule()


_default: Application | None = None
_lock = threading.Lock()


def default_application() -> Application:
    """The real-mode application behind the package-level functions."""
    global _default
    with _lock:
        if _default is None:
            _default = create_application("real")
        return _default
