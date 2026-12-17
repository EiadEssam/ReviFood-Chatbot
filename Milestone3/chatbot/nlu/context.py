"""Adds conversation memory to a model's single-message understanding."""

from __future__ import annotations

from dataclasses import replace

from ...contracts import ConversationState, IntentName, NLUResult, ResponseStatus
from ..catalog import Catalog
from ..state import Memory
from .cues import Cues

_ABOUT_RESTAURANT = (IntentName.DETAILS, IntentName.REVIEWS)


def contextualize(
    raw: NLUResult,
    cues: Cues,
    state: ConversationState,
    memory: Memory,
    catalog: Catalog,
) -> NLUResult:
    """Fill gaps from memory and list what is still missing.

    Values stated in the current message always win over remembered ones.
    """
    intent = _resolve_intent(raw, cues, state, memory)
    if raw.status is ResponseStatus.UNSUPPORTED:
        return replace(raw, intent=intent)

    if intent in _ABOUT_RESTAURANT:
        known = (
            raw.restaurant_name
            or cues.ordinal is not None
            or memory.focus
            or memory.last_results
        )
        return _finish(raw, intent, () if known else ("restaurant_name",))

    if intent not in (IntentName.RECOMMEND, IntentName.CUISINES):
        return replace(raw, intent=intent)

    location_id = raw.location_id
    if location_id is None and "location_id" not in raw.missing_fields:
        location_id = state.current_location_id
    wants_any = wants_any_cuisine(cues, state)
    cuisine_id = raw.cuisine_id
    unclear = "cuisine_id" in raw.missing_fields
    if cuisine_id is None and not (wants_any or unclear or cues.rejects):
        cuisine_id = state.current_cuisine_id
    result = replace(raw, location_id=location_id, cuisine_id=cuisine_id)
    if intent is IntentName.CUISINES:
        return _finish(replace(result, missing_fields=(), ambiguities=()), intent, ())

    missing = []
    if cuisine_id is None and (
        "cuisine_id" in raw.missing_fields
        or not (wants_any or memory.any_cuisine or not catalog.cuisines(location_id))
    ):
        missing.append("cuisine_id")
    if location_id is None:
        missing.append("location_id")
    if raw.ambiguities and raw.missing_fields[:1] == ("location_id",):
        missing.reverse()  # the field the ambiguities describe comes first
    return _finish(result, intent, tuple(missing))


def wants_any_cuisine(cues: Cues, state: ConversationState) -> bool:
    refused = (cues.plain_no or cues.unsure) and state.pending_intent is IntentName.RECOMMEND
    return cues.any_cuisine or refused


def _resolve_intent(
    raw: NLUResult, cues: Cues, state: ConversationState, memory: Memory
) -> IntentName:
    pending = state.pending_intent
    if pending in _ABOUT_RESTAURANT:
        # We asked "which restaurant?": a bare name or number answers that.
        tentative = raw.intent in (IntentName.UNKNOWN, IntentName.SEARCH) or (
            raw.restaurant_name is not None and (raw.confidence or 0) < 0.5
        )
        if tentative and (cues.refers_to_restaurant or raw.restaurant_name):
            return pending
        only_area = raw.location_id and not raw.cuisine_id and not raw.restaurant_name
        if memory.candidates and only_area and (raw.confidence or 0) < 0.9:
            return pending  # "the one in Al Rehab"
    if raw.intent is not IntentName.UNKNOWN:
        is_slot_answer = (
            raw.intent is IntentName.RECOMMEND
            and pending is IntentName.CUISINES
            and raw.location_id is not None
            and raw.cuisine_id is None
            and (raw.confidence or 0) < 0.9
        )
        return IntentName.CUISINES if is_slot_answer else raw.intent
    if raw.location_id or raw.cuisine_id or cues.rejects or wants_any_cuisine(cues, state):
        return IntentName.RECOMMEND
    if cues.more and cues.ordinal is None:
        return IntentName.RECOMMEND
    if cues.refers_to_restaurant and (memory.last_results or memory.focus):
        return pending if pending in _ABOUT_RESTAURANT else IntentName.DETAILS
    return IntentName.UNKNOWN


def _finish(
    result: NLUResult, intent: IntentName, missing: tuple[str, ...]
) -> NLUResult:
    partial = bool(missing or result.ambiguities)
    return replace(
        result,
        intent=intent,
        missing_fields=missing,
        status=ResponseStatus.PARTIAL if partial else ResponseStatus.SUCCESS,
    )
