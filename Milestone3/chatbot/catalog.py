"""Read-only view of what the recommendation engine supports.

Identifiers always come from Eyad's module. This class only connects them to
the words people use and to display labels.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..contracts import CuisineOption, LocationOption, RecommendationService
from .nlu.lexicon import (
    CUISINE_WORDS,
    LOCATION_ALIASES,
    LOCATION_LABELS_AR,
    NARROWER_FOODS,
    NON_FOOD_WORDS,
    NarrowerFood,
)
from .nlu.matcher import PhraseMatcher, Span
from .nlu.text import tokenize


def _words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[^\W_]+", text.lower()))


def _contains(haystack: tuple[str, ...], phrase: str) -> bool:
    needle = _words(phrase)
    size = len(needle)
    return any(haystack[i : i + size] == needle for i in range(len(haystack)))


@dataclass
class _Vocabulary:
    matcher: PhraseMatcher
    narrower: list[tuple[PhraseMatcher, NarrowerFood, tuple[str, ...]]] = field(
        default_factory=list
    )


class Catalog:
    def __init__(self, service: RecommendationService) -> None:
        self._service = service
        self.refresh()

    def refresh(self) -> None:
        """Forget cached options, for example after the database is rebuilt."""
        self._locations: tuple[LocationOption, ...] | None = None
        self._cuisines: dict[str | None, tuple[CuisineOption, ...]] = {}
        self._vocabulary: _Vocabulary | None = None
        self._location_matcher: PhraseMatcher | None = None

    # Supported options ------------------------------------------------------

    def locations(self) -> tuple[LocationOption, ...]:
        if self._locations is None:
            self._locations = tuple(self._service.get_supported_locations())
        return self._locations

    def cuisines(self, location_id: str | None = None) -> tuple[CuisineOption, ...]:
        if location_id not in self._cuisines:
            options = tuple(self._service.get_supported_cuisines(location_id))
            self._cuisines[location_id] = options
        return self._cuisines[location_id]

    def has_location(self, location_id: str) -> bool:
        return any(o.location_id == location_id for o in self.locations())

    def has_cuisine(self, cuisine_id: str, location_id: str | None = None) -> bool:
        return any(o.cuisine_id == cuisine_id for o in self.cuisines(location_id))

    def areas_serving(self, cuisine_id: str) -> tuple[str, ...]:
        """Areas with at least one recommendable restaurant of this cuisine."""
        return tuple(
            o.location_id
            for o in self.locations()
            if self.has_cuisine(cuisine_id, o.location_id)
        )

    # Labels -----------------------------------------------------------------

    def location_label(self, location_id: str, language: str) -> str:
        if language == "ar" and location_id in LOCATION_LABELS_AR:
            return LOCATION_LABELS_AR[location_id]
        for option in self.locations():
            if option.location_id == location_id:
                return option.display_name
        return location_id

    def cuisine_label(self, cuisine_id: str, language: str) -> str:
        if language == "ar" and cuisine_id in CUISINE_WORDS:
            return CUISINE_WORDS[cuisine_id].label_ar
        for option in self.cuisines():
            if option.cuisine_id == cuisine_id:
                return option.display_name
        return cuisine_id.replace("_", " ").capitalize()

    # Query vocabulary -------------------------------------------------------

    def location_matcher(self) -> PhraseMatcher:
        """Matches location wording to supported location ids."""
        if self._location_matcher is None:
            entries = []
            for option in self.locations():
                names = (option.display_name, option.location_id.replace("_", " "))
                for alias in names + LOCATION_ALIASES.get(option.location_id, ()):
                    entries.append((alias, option.location_id))
            self._location_matcher = PhraseMatcher(entries, fuzzy=True)
        return self._location_matcher

    def cuisine_matcher(self) -> PhraseMatcher:
        """Matches cuisine wording to a tuple of ids; an empty tuple = unsupported."""
        return self._vocab().matcher

    def cuisine_spans(self, text: str) -> list[Span]:
        return self.cuisine_matcher().find(tokenize(text))

    def narrower_food(self, text: str, cuisine_id: str, language: str) -> str | None:
        """ "Koshary" when the user asked for it and got the wider "Egyptian"."""
        tokens = tokenize(text)
        for matcher, food, bound in self._vocab().narrower:
            if cuisine_id in bound and matcher.find(tokens):
                return food.label_ar if language == "ar" else food.label_en
        return None

    def _vocab(self) -> _Vocabulary:
        if self._vocabulary is None:
            self._vocabulary = self._build_vocabulary(self.cuisines())
        return self._vocabulary

    @staticmethod
    def _build_vocabulary(options: tuple[CuisineOption, ...]) -> _Vocabulary:
        published = {option.cuisine_id for option in options}
        entries: list[tuple[str, tuple[str, ...]]] = []
        for option in options:
            entries.append((option.display_name, (option.cuisine_id,)))
            entries.append((option.cuisine_id.replace("_", " "), (option.cuisine_id,)))
        for cuisine_id, words in CUISINE_WORDS.items():
            bound = (cuisine_id,) if cuisine_id in published else ()
            entries.extend((alias, bound) for alias in words.aliases)

        narrower = []
        for food in NARROWER_FOODS:
            owners = tuple(
                option.cuisine_id
                for option in options
                if any(
                    _contains(_words(c), food.category)
                    for c in option.source_category_names
                )
            )
            entries.extend((alias, owners) for alias in food.aliases)
            matcher = PhraseMatcher([(alias, True) for alias in food.aliases], fuzzy=True)
            narrower.append((matcher, food, owners))

        owner: dict[str, set[str]] = {}
        for option in options:
            for category in option.source_category_names:
                kept = [w for w in _words(category) if w not in NON_FOOD_WORDS]
                if kept:
                    owner.setdefault(" ".join(kept), set()).add(option.cuisine_id)
        entries.extend((phrase, tuple(sorted(ids))) for phrase, ids in owner.items())
        return _Vocabulary(PhraseMatcher(entries, fuzzy=True), narrower)
