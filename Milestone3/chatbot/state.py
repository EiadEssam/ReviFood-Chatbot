"""Conversation memory stored inside the shared, immutable ConversationState.

Extra memory (last results, the restaurant being discussed, ...) lives in
``ConversationState.metadata``. That field only accepts scalars, so lists are
kept as JSON text. There is no global store: whoever owns the session owns the
state object, so two sessions can never see each other's data.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, replace
from typing import Any

from ..contracts import ChatbotResponse, ConversationState, ConversationTurn, NLUResult

MAX_HISTORY_TURNS = 40
_KEY = "chatbot_memory"
_PREFERENCE = "language_preference"


@dataclass(frozen=True)
class PlaceRef:
    place_id: str
    title: str


@dataclass(frozen=True)
class Memory:
    last_results: tuple[PlaceRef, ...] = ()  # what "the first one" points to
    shown_ids: tuple[str, ...] = ()  # excluded by "show me another"
    focus: PlaceRef | None = None  # what "its reviews" points to
    candidates: tuple[PlaceRef, ...] = ()  # offered in a "which one?" question
    any_cuisine: bool = False
    reply_language: str | None = None
    aspects: tuple[str, ...] = ()  # kept while asking "which one?"
    review_filter: str | None = None
    wishes: tuple[str, ...] = ()  # filters we cannot apply, until we have said so
    act: str | None = None  # "compare" or "explain" while a question is open
    comparison: tuple[PlaceRef, ...] = ()  # restaurants chosen so far
    compare_queue: tuple[str, ...] = ()  # names still to be looked up
    avoid: tuple[str, ...] = ()  # cuisines ruled out: "anything but pizza"
    alternative_to: str | None = None  # unknown restaurant we are replacing
    koshary_only: bool = False  # narrow food request, not a new cuisine ID

    def dump(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def _place(value: Any) -> PlaceRef:
    return PlaceRef(str(value["place_id"]), str(value["title"]))


def read_memory(state: ConversationState) -> Memory:
    raw = state.metadata.get(_KEY)
    if not isinstance(raw, str):
        return Memory()
    try:
        data: dict[str, Any] = json.loads(raw)
        for key in ("last_results", "candidates", "comparison"):
            data[key] = tuple(_place(p) for p in data[key])
        for key in ("shown_ids", "aspects", "wishes", "compare_queue", "avoid"):
            data[key] = tuple(data[key])
        data["focus"] = _place(data["focus"]) if data["focus"] else None
        return Memory(**data)
    except (ValueError, KeyError, TypeError):
        return Memory()  # damaged memory must not break the conversation


def write_memory(state: ConversationState, memory: Memory) -> ConversationState:
    return replace(state, metadata={**state.metadata, _KEY: memory.dump()})


def new_conversation(
    session_id: str | None = None, language_preference: str | None = None
) -> ConversationState:
    """Start an isolated conversation. ``language_preference`` is ar, en or None."""
    state = ConversationState(session_id=session_id or uuid.uuid4().hex)
    return set_language_preference(state, language_preference)


def set_language_preference(
    state: ConversationState, language: str | None
) -> ConversationState:
    metadata = {**state.metadata, _PREFERENCE: language}
    return replace(state, metadata=metadata)


def language_preference(state: ConversationState) -> str | None:
    value = state.metadata.get(_PREFERENCE)
    return value if value in ("ar", "en") else None


def append_turn(
    state: ConversationState, message: str, nlu: NLUResult, response: ChatbotResponse
) -> ConversationState:
    turns = state.history + (
        ConversationTurn(role="user", message=message, nlu=nlu),
        ConversationTurn(
            role="assistant", message=response.message, status=response.status
        ),
    )
    return replace(
        state, history=turns[-MAX_HISTORY_TURNS:], turn_count=state.turn_count + 1
    )
