"""Works out which restaurant the user means."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher

from ..contracts import NLUResult, RecommendationService, RestaurantRecord
from ..recommendation.service import normalize_name, typo_distance
from .catalog import Catalog
from .nlu.cues import Cues
from .nlu.lexicon import BRAND_SPELLINGS, FILLERS
from .nlu.text import tokenize
from .state import Memory, PlaceRef


@dataclass(frozen=True)
class Reference:
    """Exactly one of the first fields describes the outcome."""

    place: PlaceRef | None = None
    candidates: tuple[PlaceRef, ...] = ()  # several possible restaurants
    records: tuple[RestaurantRecord, ...] = ()  # the candidates' details, if known
    out_of_range: int | None = None  # the list has only this many entries
    unknown_name: str | None = None
    nothing_to_refer_to: bool = False
    other_area: bool = False  # the name exists, but not in the area asked for


class ReferenceResolver:
    def __init__(self, service: RecommendationService, catalog: Catalog) -> None:
        self._service = service
        self._catalog = catalog

    def resolve(self, nlu: NLUResult, cues: Cues, memory: Memory) -> Reference:
        listed = memory.candidates or memory.last_results
        if cues.ordinal is not None and listed:
            return self.by_position(cues.ordinal, listed)
        if nlu.restaurant_name:
            return self.by_name(nlu.restaurant_name, nlu.location_id, listed)
        if memory.candidates:
            return self._narrow(memory.candidates, nlu.location_id)
        if memory.focus is not None:
            return Reference(place=memory.focus)
        if len(memory.last_results) == 1:
            return Reference(place=memory.last_results[0])
        if memory.last_results:
            return Reference(candidates=memory.last_results)
        return Reference(nothing_to_refer_to=True)

    def guess(self, nlu: NLUResult, cues: Cues, memory: Memory) -> Reference:
        """For leftover words that only *might* be a name: whole words must match.

        ``search_restaurants`` also matches inside words ("but" in "Butcher").
        """
        found = self.resolve(nlu, cues, memory)
        name = nlu.restaurant_name or ""
        if not found.records or _plain(name) in BRAND_SPELLINGS:
            return found
        shorter = self._without_food_words(name) or name
        kept = tuple(
            r
            for r in found.records
            if same_name(name, r.title) or same_name(shorter, r.title)
            or typo_distance(normalize_name(shorter), normalize_name(r.title)) is not None
        )
        if not kept:
            return Reference(unknown_name=name)
        places = tuple(PlaceRef(r.place_id, r.title) for r in kept)
        if len(places) == 1 and not found.other_area:
            return Reference(place=places[0], records=kept)
        return Reference(candidates=places, records=kept, other_area=found.other_area)

    @staticmethod
    def by_position(ordinal: int, listed: tuple[PlaceRef, ...]) -> Reference:
        index = len(listed) if ordinal == -1 else ordinal
        if 1 <= index <= len(listed):
            return Reference(place=listed[index - 1])
        return Reference(out_of_range=len(listed))

    def by_name(
        self, name: str, location_id: str | None, listed: tuple[PlaceRef, ...] = ()
    ) -> Reference:
        on_screen = [place for place in listed if same_name(name, place.title)]
        if len(on_screen) == 1:
            return Reference(place=on_screen[0])
        if len(on_screen) > 1:
            return self._narrow(tuple(on_screen), location_id)
        found = self._search(name, location_id)
        other_area = False
        if not found and location_id is not None:
            found, other_area = self._search(name, None), True
        if not found:
            return Reference(unknown_name=name)
        places = tuple(PlaceRef(r.place_id, r.title) for r in found)
        if len(places) == 1 and not other_area:
            return Reference(place=places[0], records=found)
        return Reference(candidates=places, records=found, other_area=other_area)

    def _search(
        self, name: str, location_id: str | None
    ) -> tuple[RestaurantRecord, ...]:
        """The user's words first, then a known English spelling of the brand."""
        found = {r.place_id: r for r in self._service.search_restaurants(name, location_id)}
        brand = BRAND_SPELLINGS.get(_plain(name))
        if brand:
            for record in self._service.search_restaurants(brand, location_id):
                found.setdefault(record.place_id, record)
        if not found:
            shorter = self._without_food_words(name)
            if shorter:
                return self._search(shorter, location_id)
        return tuple(found.values())

    def _without_food_words(self, name: str) -> str | None:
        """ "كنتاكي للفراخ" -> "كنتاكي". None when nothing distinctive is left."""
        tokens = tokenize(name)
        food = {
            i
            for span in self._catalog.cuisine_spans(name)
            for i in range(span.start, span.end)
        }
        kept = [t for i, t in enumerate(tokens) if i not in food]
        if not food or not any(not t.forms & FILLERS and len(t.norm) > 2 for t in kept):
            return None
        return " ".join(t.raw for t in kept)

    def _narrow(
        self, places: tuple[PlaceRef, ...], location_id: str | None
    ) -> Reference:
        """Several branches: "the one in Al Rehab" may settle it."""
        records = tuple(self._service.get_restaurant_details(p.place_id) for p in places)
        if location_id is not None:
            nearby = tuple(r for r in records if r.location_id == location_id)
            if len(nearby) == 1:
                return Reference(place=PlaceRef(nearby[0].place_id, nearby[0].title))
            records = nearby or records
        return Reference(
            candidates=tuple(PlaceRef(r.place_id, r.title) for r in records),
            records=records,
        )


def _plain(text: str) -> str:
    return " ".join(t.norm for t in tokenize(text))


def same_name(query: str, title: str) -> bool:
    """True if every word of the query appears in the title, or nearly so."""
    wanted = [t.norm for t in tokenize(query)]
    words = [t.norm for t in tokenize(title)]
    if not wanted or not words:
        return False
    if all(_close(word, words) for word in wanted):
        return True
    return SequenceMatcher(None, " ".join(wanted), " ".join(words)).ratio() >= 0.88


def _close(word: str, words: list[str]) -> bool:
    return any(
        word == other
        or (min(len(word), len(other)) >= 5
            and SequenceMatcher(None, word, other).ratio() >= 0.85)
        for other in words
    )  # fmt: skip
