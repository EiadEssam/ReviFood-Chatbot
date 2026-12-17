"""Rule-based NLU: the first registered understanding model.

It reads only the current message. Memory of earlier turns is added afterwards
by ``context.contextualize``, so any future model gets multi-turn behaviour
without having to implement it.
"""

from __future__ import annotations

import re

from ...contracts import (
    ConversationState,
    ErrorCode,
    ErrorDetail,
    IntentName,
    NLUResult,
    ResponseStatus,
)
from ..catalog import Catalog
from ..routing import BuildContext
from . import lexicon as lx
from .cues import DIRECT_NEGATION, NEGATION, Cues, covered, read_cues
from .matcher import PhraseMatcher, Span
from .text import Token, tokenize


def _matcher(phrases: tuple[str, ...], **options: bool) -> PhraseMatcher:
    return PhraseMatcher(((phrase, True) for phrase in phrases), **options)


_STRONG = _matcher(lx.RECOMMEND_STRONG, fuzzy=True)
_SUPERLATIVE = _matcher(lx.SUPERLATIVES)
_WEAK = _matcher(lx.RECOMMEND_WEAK)
_REVIEWS = _matcher(lx.REVIEW_WORDS, possessive=True)
_SENTIMENT = _matcher(lx.NEGATIVE_WORDS + lx.POSITIVE_WORDS, possessive=True)
_COMPLAINT_NOUNS = _matcher(
    tuple(w for w in lx.NEGATIVE_WORDS if w not in {"وحش", "وحشة", "bad", "negative"}),
    possessive=True,
)
_ASPECTS = _matcher(tuple(w for v in lx.ASPECTS.values() for w in v), possessive=True)
_FIRM_ASPECTS = _matcher(
    tuple(
        w for v in lx.ASPECTS.values() for w in v if w not in lx.WEAK_ASPECT_WORDS
    ),
    possessive=True,
)
_LOCATION_LIST = _matcher(lx.LOCATION_LIST)
_CUISINE_LIST = _matcher(lx.CUISINE_LIST)
_SEARCH = _matcher(lx.SEARCH_WORDS)
_SOCIAL = _matcher(lx.GREETINGS + lx.THANKS + lx.HELP + lx.RESET)
_ACTS = _matcher(lx.COMPARE + lx.EXPLAIN + lx.UNSURE)
_REFERENCE = _matcher(
    lx.PRONOUNS + tuple(w for v in lx.ORDINALS.values() for w in v)
)
_LIST_CUES = _matcher(lx.MORE + lx.ANY_CUISINE, strict=True)
_FILTERS = _matcher(tuple(w for v in lx.UNAPPLIED_FILTERS.values() for w in v))
_OUT_OF_SCOPE = PhraseMatcher([(p, p) for p in lx.OUT_OF_SCOPE_LOCATIONS], fold=False)
_VAGUE = PhraseMatcher(list(lx.VAGUE_LOCATIONS.items()))
_WEAK_TOKENS = frozenset(t.norm for w in lx.RECOMMEND_WEAK for t in tokenize(w))
_QUOTED = re.compile(r"[\"“«]([^\"”»]{2,60})[\"”»]")


def build(context: BuildContext) -> "RuleBasedNLU":
    """Factory named in ``config/models.json``."""
    return RuleBasedNLU(context.catalog)


def rejected_cuisines(tokens: tuple[Token, ...], spans: list[Span]) -> list[Span]:
    """Cuisines the user ruled out: "not Italian", "مش عايز سمك"."""
    ends = [negation.end for negation in NEGATION.find(tokens)]
    directly = {negation.end for negation in DIRECT_NEGATION.find(tokens)}
    rejected = [span for span in spans if span.start in directly]
    for end in ends:
        # Only the first food after "not": "not seafood, burgers" wants burgers.
        after = [span for span in spans if 0 <= span.start - end <= 1]
        rejected += after[:1]
    return [span for span in spans if span in rejected]


class RuleBasedNLU:
    def __init__(self, catalog: Catalog) -> None:
        self._catalog = catalog

    def understand_query(
        self, message: str, conversation_state: ConversationState
    ) -> NLUResult:
        tokens = tokenize(message)
        cues = read_cues(message, tokens)
        asked_for_place = (
            conversation_state.pending_intent
            in (IntentName.RECOMMEND, IntentName.CUISINES)
            and conversation_state.current_location_id is None
        )

        place_spans = self._catalog.location_matcher().find(tokens)
        location_ids = tuple(dict.fromkeys(span.value for span in place_spans))
        if not location_ids and asked_for_place:
            location_ids = self._short_location_answer(tokens)
        used = covered(place_spans)
        outside = [] if location_ids else _OUT_OF_SCOPE.find(tokens, used)
        vague = [] if location_ids or outside else _VAGUE.find(tokens, used)
        used |= covered(outside) | covered(vague)

        cuisine_spans = self._catalog.cuisine_matcher().find(tokens, used)
        rejected = rejected_cuisines(tokens, cuisine_spans)
        used |= covered(rejected)
        cuisine_spans = [span for span in cuisine_spans if span not in rejected]
        intent, explicit = self._intent(tokens, cues, used, cuisine_spans)
        if outside and intent in (IntentName.DETAILS, IntentName.REVIEWS):
            # "Address of Some Cafe, Zamalek": the area is part of the name.
            used -= covered(outside)
            outside = []
        about_restaurant = intent in (
            IntentName.DETAILS,
            IntentName.REVIEWS,
            IntentName.SEARCH,
        )
        name = None
        if about_restaurant or not explicit:
            name_used = used
            if intent is IntentName.RECOMMEND and cues.count is not None:
                name_used = used | {
                    i for i, token in enumerate(tokens)
                    if token.norm in ("مطعمين", "مكانين")
                }
            name = self._restaurant_name(
                message, tokens, name_used, cuisine_spans
            )
        if intent is IntentName.SEARCH and name is None:
            # "Do you have sushi?" is a request for options, not a name lookup.
            has_slot = cuisine_spans or location_ids
            intent = IntentName.RECOMMEND if has_slot else IntentName.UNKNOWN
            about_restaurant = False

        if about_restaurant and not cues.refers_to_restaurant and cuisine_spans:
            name = name or self._surface(message, tokens, cuisine_spans[0])
        cuisines = () if about_restaurant else cuisine_spans

        if intent is IntentName.UNKNOWN and (
            cuisines or location_ids or outside or vague
        ):
            intent = IntentName.RECOMMEND

        result = {
            "intent": intent,
            "restaurant_name": name,
            "top_k": cues.count,
            "confidence": self._confidence(intent, explicit, name),
        }
        wants_food = explicit or intent is IntentName.RECOMMEND
        if wants_food and not (about_restaurant or location_ids or outside or vague):
            stranger = self._unknown_place(message, tokens, used, cuisine_spans)
        else:
            stranger = None
        if outside or stranger:
            surface = stranger or self._surface(message, tokens, outside[0])
            return self._unsupported(
                result, ErrorCode.UNSUPPORTED_LOCATION, "location_id", surface,
                cuisine_id=self._single_cuisine(cuisines),
            )  # fmt: skip

        location_id = location_ids[0] if len(location_ids) == 1 else None
        options = location_ids if len(location_ids) > 1 else ()
        if vague:
            options = tuple(
                i for i in vague[0].value if self._catalog.has_location(i)
            )
        if options and not about_restaurant:
            return NLUResult(
                **result,
                cuisine_id=self._single_cuisine(cuisines),
                missing_fields=("location_id",),
                ambiguities=tuple(
                    self._catalog.location_label(i, "en") for i in options
                ),
                status=ResponseStatus.PARTIAL,
            )

        cuisine_ids = tuple(dict.fromkeys(i for span in cuisines for i in span.value))
        if cuisines and not cuisine_ids:
            return self._unsupported(
                result, ErrorCode.UNSUPPORTED_CUISINE, "cuisine_id",
                self._surface(message, tokens, cuisines[0]), location_id=location_id,
            )  # fmt: skip
        if len(cuisine_ids) > 1:
            return NLUResult(
                **result,
                location_id=location_id,
                missing_fields=("cuisine_id",),
                ambiguities=tuple(
                    self._catalog.cuisine_label(i, "en") for i in cuisine_ids
                ),
                status=ResponseStatus.PARTIAL,
            )
        return NLUResult(
            **result,
            location_id=location_id,
            cuisine_id=cuisine_ids[0] if cuisine_ids else None,
        )

    # Intent -------------------------------------------------------------------

    @staticmethod
    def _intent(
        tokens: tuple[Token, ...],
        cues: Cues,
        used: set[int],
        cuisine_spans: list[Span],
    ) -> tuple[IntentName, bool]:
        """Return the intent and whether the wording stated it explicitly."""
        strong = bool(_STRONG.find(tokens, used))
        if _CUISINE_LIST.find(tokens, used) and not strong:
            return IntentName.CUISINES, True
        if _LOCATION_LIST.find(tokens, used) and not (strong or cuisine_spans):
            return IntentName.LOCATIONS, True
        if strong and not cues.refers_to_restaurant:
            return IntentName.RECOMMEND, True
        ranked = _SUPERLATIVE.find(tokens, used) and (used or cuisine_spans)
        if ranked and not cues.refers_to_restaurant and not (
            RuleBasedNLU._has_name_words(tokens, used, cuisine_spans)
        ):  # fmt: skip
            return IntentName.RECOMMEND, True  # "best in Al Rehab by reviews"
        if cues.refers_to_restaurant and cues.review_filter:
            return IntentName.REVIEWS, True  # "is their food bad?"
        if _REVIEWS.find(tokens, used) or _COMPLAINT_NOUNS.find(tokens, used):
            return IntentName.REVIEWS, True
        numbered = cues.ordinal is not None and not cues.aspects  # "number 2"
        if _FIRM_ASPECTS.find(tokens, used) and not numbered:
            return IntentName.DETAILS, True
        if cues.aspects and "open_now" not in cues.unapplied_filters:
            weak_recommend = cuisine_spans or _WEAK.find(tokens, used)
            if cues.refers_to_restaurant or not weak_recommend:
                return IntentName.DETAILS, True
            if RuleBasedNLU._has_name_words(tokens, used, cuisine_spans):
                return IntentName.DETAILS, True
        if _SEARCH.find(tokens, used):
            return IntentName.SEARCH, True
        if strong or (cues.more and cues.ordinal is None):
            return IntentName.RECOMMEND, True
        if _WEAK.find(tokens, used) or cues.unapplied_filters:
            if not RuleBasedNLU._has_name_words(tokens, used, cuisine_spans):
                return IntentName.RECOMMEND, True
            return IntentName.RECOMMEND, False
        return IntentName.UNKNOWN, False

    @staticmethod
    def _confidence(intent: IntentName, explicit: bool, name: str | None) -> float:
        if explicit:
            return 0.9
        if name is not None:
            return 0.4  # only a guess that the leftover words are a name
        return 0.0 if intent is IntentName.UNKNOWN else 0.7

    # Slots --------------------------------------------------------------------

    @staticmethod
    def _short_location_answer(tokens: tuple[Token, ...]) -> tuple[str, ...]:
        words = [t for t in tokens if t.norm not in lx.FILLERS]
        if len(words) != 1:
            return ()
        return tuple(
            location_id
            for location_id, answers in lx.LOCATION_SHORT_ANSWERS.items()
            if PhraseMatcher([(a, True) for a in answers]).find(words)
        )

    @staticmethod
    def _keyword_tokens(tokens: tuple[Token, ...], used: set[int]) -> set[int]:
        hard = set(used)
        for matcher in (
            _STRONG, _REVIEWS, _SENTIMENT, _ASPECTS, _LOCATION_LIST,
            _CUISINE_LIST, _SEARCH, _SOCIAL, _REFERENCE, _LIST_CUES, _FILTERS, _ACTS,
        ):  # fmt: skip
            hard |= covered(matcher.find(tokens))
        return hard

    @staticmethod
    def _is_filler(token: Token) -> bool:
        return bool(token.forms & lx.FILLERS) or token.norm.isdigit()

    @classmethod
    def _has_name_words(
        cls, tokens: tuple[Token, ...], used: set[int], cuisine_spans: list[Span]
    ) -> bool:
        skip = cls._keyword_tokens(tokens, used) | covered(cuisine_spans)
        skip |= covered(_WEAK.find(tokens))
        return any(
            i not in skip and not cls._is_filler(t) for i, t in enumerate(tokens)
        )

    @classmethod
    def _restaurant_name(
        cls,
        message: str,
        tokens: tuple[Token, ...],
        used: set[int],
        cuisine_spans: list[Span],
    ) -> str | None:
        """Longest run of words that are not vocabulary; original spelling kept."""
        quoted = _QUOTED.search(message)
        if quoted:
            return quoted.group(1).strip()
        hard = cls._keyword_tokens(tokens, used)
        cuisine = covered(cuisine_spans)
        best: list[int] = []
        run: list[int] = []
        for i in range(len(tokens) + 1):
            if i < len(tokens) and i not in hard:
                run.append(i)
                continue
            while run and cls._is_filler(tokens[run[0]]) and run[0] not in cuisine:
                run.pop(0)
            while run and cls._is_filler(tokens[run[-1]]) and run[-1] not in cuisine:
                run.pop()
            if len(run) > len(best):
                best = run
            run = []
        distinctive = any(
            i not in cuisine
            and not cls._is_filler(tokens[i])
            and not tokens[i].forms & _WEAK_TOKENS
            for i in best
        )
        if not distinctive:
            return None
        return message[tokens[best[0]].start : tokens[best[-1]].end]

    @classmethod
    def _unknown_place(
        cls,
        message: str,
        tokens: tuple[Token, ...],
        used: set[int],
        cuisine_spans: list[Span],
    ) -> str | None:
        """A word after "in ..." that we do not know is an area we do not cover."""
        skip = cls._keyword_tokens(tokens, used) | covered(cuisine_spans)
        for i, token in enumerate(tokens[:-1]):
            following = tokens[i + 1]
            if (
                token.norm in lx.PREPOSITIONS
                and i + 1 not in skip
                and not cls._is_filler(following)
                and not following.forms & _WEAK_TOKENS
            ):
                return message[following.start : following.end]
        return None

    @staticmethod
    def _single_cuisine(spans: list[Span]) -> str | None:
        ids = {i for span in spans for i in span.value}
        return ids.pop() if len(ids) == 1 else None

    @staticmethod
    def _surface(message: str, tokens: tuple[Token, ...], span: Span) -> str:
        return message[tokens[span.start].start : tokens[span.end - 1].end]

    @staticmethod
    def _unsupported(
        result: dict, code: ErrorCode, field: str, mention: str, **slots: str | None
    ) -> NLUResult:
        return NLUResult(
            **result,
            **slots,
            status=ResponseStatus.UNSUPPORTED,
            error=ErrorDetail(
                code=code,
                message="The user mentioned a value the dataset does not cover",
                field=field,
                details={"mention": mention},
            ),
        )
