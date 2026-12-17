"""Loads models from a JSON manifest, so adding one needs no chatbot code change."""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Iterable, Mapping

from .registry import ModelRegistry, ModelSpec


class ManifestError(ValueError):
    """The model manifest is malformed."""


@dataclass(frozen=True)
class BuildContext:
    """Passed to every model factory. Most factories can ignore it."""

    mode: str
    catalog: Any = None


_ALLOWED = {
    "id", "task", "factory", "modes", "languages", "priority",
    "tags", "owner", "description", "is_mock", "enabled",
}  # fmt: skip


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        entries = data["models"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"Cannot read model manifest {path}: {exc}") from exc
    if not isinstance(entries, list):
        raise ManifestError("'models' must be a list")
    return entries


def register_entries(
    registry: ModelRegistry,
    entries: Iterable[Mapping[str, Any]],
    context: BuildContext,
) -> None:
    for entry in entries:
        missing = {"id", "task", "factory"} - set(entry)
        unknown = set(entry) - _ALLOWED
        if missing or unknown:
            raise ManifestError(
                f"Entry {entry.get('id', '?')}: missing {sorted(missing)}, "
                f"unknown {sorted(unknown)}"
            )
        if not entry.get("enabled", True):
            continue
        if context.mode not in entry.get("modes", ["real"]):
            continue
        registry.register(
            ModelSpec(
                model_id=entry["id"],
                task=entry["task"],
                loader=partial(_build, entry["factory"], context),
                languages=frozenset(entry.get("languages", ())),
                priority=int(entry.get("priority", 0)),
                tags=frozenset(entry.get("tags", ())),
                owner=entry.get("owner", ""),
                description=entry.get("description", ""),
                is_mock=bool(entry.get("is_mock", False)),
            )
        )


def _build(path: str, context: BuildContext) -> Any:
    module_name, _, attribute = path.partition(":")
    if not attribute:
        raise ManifestError(f"Factory '{path}' must look like 'package.module:function'")
    return getattr(importlib.import_module(module_name), attribute)(context)
