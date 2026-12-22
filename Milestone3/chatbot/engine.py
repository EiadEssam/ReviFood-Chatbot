"""Chatbot orchestration.

message -> NLU -> conversation state -> validation -> recommendation interface
        -> grounded reply -> ChatbotResponse
"""

from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import dataclass, field, replace

from ..contracts import (
    ChatbotResponse,
    ContractError,
    ConversationState,
    ErrorCode,
    ErrorDetail,
    IntentName,
    InvalidInputError,
    NLUResult,
    RecommendationResponse,
    RecommendationService,
    ResponseStatus,
    RestaurantRecord,
    ReviewRecord,
)
from .catalog import Catalog
from .evidence import (
    EvidenceReader,
    PlaceProfile,
    RankFacts,
    filter_reviews,
    group_by_opinion,
    review_text,
    unique_texts,
)
from .nlu.context import contextualize, wants_any_cuisine
from .nlu.cues import Cues, read_cues
from .nlu.lexicon import BOTH, COMPARE, FILLERS
from .nlu.koshary_scope import name_matches, requested
from .nlu.matcher import PhraseMatcher
from .nlu.rules import rejected_cuisines
from .nlu.text import detect_language, tokenize
from .references import Reference, ReferenceResolver
from .responses import Facts, ReplyKind, Responder
from .routing import RouteTrace, collect_traces
from .state import (
    Memory,
    PlaceRef,
    append_turn,
    language_preference,
    new_conversation,
    read_memory,
    write_memory,
)

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 3
MAX_LISTED = 6  # entries in a "which one?" question
MAX_COMPARED = 3
MAX_MESSAGE_LENGTH = 500
_MAX_FETCH = 100
_ANALYZE = re.compile(
    r"^\s*(?:please\s+)?(?:analy[sz]e|classify|حلل|حللي|صنف|صنفلي)\b[^:：\"“«]*"
    r"[:：\"“«]\s*(?P<text>.+?)[\"”»]?\s*$",
    re.IGNORECASE | re.DOTALL,
)
_JOINERS = re.compile(
    r"\s+(?:and|with|versus|vs\.?|or|to|مع|ولا|و|w|wala)\s+|\s+و(?=[^\W\d_]{3})|[,،]",
    re.IGNORECASE,
)
_COMPARE_WORDS = PhraseMatcher([(w, True) for w in COMPARE + BOTH], possessive=True)


@dataclass(frozen=True)
class TurnResult:
    """One completed turn: the contract response plus the state to keep."""

    response: ChatbotResponse
    state: ConversationState
    facts: Facts  # exactly what the reply was built from; used by the interface
    traces: tuple[RouteTrace, ...] = ()

    @property
    def kind(self) -> ReplyKind:
        return self.facts.kind

    @property
    def language(self) -> str:
        return self.facts.language


@dataclass(frozen=True)
class _Turn:
    message: str
    nlu: NLUResult
    cues: Cues
    state: ConversationState
    memory: Memory
    language: str


@dataclass(frozen=True)
class _Outcome:
    facts: Facts
    status: ResponseStatus
    memory: Memory
    nlu: NLUResult
    pending: IntentName | None = None
    recommendations: RecommendationResponse | None = None
    error: ErrorDetail | None = None
    state_changes: dict[str, str | None] = field(default_factory=dict)


class ChatbotEngine:
    """Implements the shared ``ChatbotService`` protocol.

    Dependencies are injected and only their interfaces are used, so mocks and
    real modules are interchangeable. The engine holds no conversation data.
    """

    def __init__(
        self,
        recommendation: RecommendationService,
        nlu: object,
        responder: Responder,
        sentiment: object | None = None,
        catalog: Catalog | None = None,
    ) -> None:
        self._service = recommendation
        self._nlu = nlu
        self._responder = responder
        self.catalog = catalog or Catalog(recommendation)
        self._sentiment = sentiment  # live analysis of new text only
        self._evidence = EvidenceReader(recommendation)
        self._references = ReferenceResolver(recommendation, self.catalog)
        self.semantic_parser = None  # opt-in research hook; default E0.2 unchanged

    # Public contract ----------------------------------------------------------

    def understand_query(
        self, message: str, conversation_state: ConversationState
    ) -> NLUResult:
        if not isinstance(message, str) or not message.strip():
            raise InvalidInputError(
                ErrorCode.INVALID_INPUT,
                "message must be a non-empty string",
                field="message",
            )
        return self._parse(message, conversation_state, read_memory(conversation_state))[0]

    def process_message(
        self, message: str, conversation_state: ConversationState
    ) -> ChatbotResponse:
        return self.converse(message, conversation_state).response

    # Multi-turn entry points ----------------------------------------------------

    def converse(self, message: str, state: ConversationState) -> TurnResult:
        """Answer one message and return the state to pass with the next one."""
        memory = read_memory(state)
        text = message if isinstance(message, str) else ""
        language = self._reply_language(text, state, memory)
        memory = replace(memory, reply_language=language)
        unknown = NLUResult(intent=IntentName.UNKNOWN, status=ResponseStatus.INVALID_INPUT)
        blank = _Turn(text, unknown, Cues(), state, memory, language)
        with collect_traces() as traces:
            if not text.strip() or not tokenize(text):
                outcome = self._say(
                    blank, ReplyKind.EMPTY_MESSAGE, ResponseStatus.INVALID_INPUT
                )
            elif len(text) > MAX_MESSAGE_LENGTH:
                outcome = self._say(
                    blank, ReplyKind.MESSAGE_TOO_LONG, ResponseStatus.INVALID_INPUT
                )
            else:
                outcome = self._guarded(blank, lambda: self._answer(text, blank))
            return self._complete(text, state, outcome, traces)

    def open_restaurant(
        self, action: str, place: PlaceRef, label: str, state: ConversationState
    ) -> TurnResult:
        """Handle a button on a restaurant: reviews, details, compare or explain."""
        memory = read_memory(state)
        language = language_preference(state) or memory.reply_language or "en"
        intent = IntentName.REVIEWS if action == "reviews" else IntentName.DETAILS
        nlu = NLUResult(intent=intent, restaurant_name=place.title, confidence=1.0)
        turn = _Turn(label, nlu, Cues(), state, memory, language)

        def work() -> _Outcome:
            if action == "compare":
                going = memory.act == "compare"
                chosen = memory.comparison if going else ()
                queue = memory.compare_queue if going else ()
                return self._collect_comparison(turn, (*chosen, place), queue)
            if action == "explain":
                return self._explain_place(turn, place)
            return self._show_place(turn, place)

        with collect_traces() as traces:
            outcome = self._guarded(turn, work)
            return self._complete(label, state, outcome, traces)

    @staticmethod
    def action_for_choice(state: ConversationState) -> str:
        """What choosing one entry of a "which one?" list should do."""
        act = read_memory(state).act
        if act in ("compare", "explain"):
            return act
        return "reviews" if state.pending_intent is IntentName.REVIEWS else "details"

    # Pipeline -------------------------------------------------------------------

    def _cues(self, message: str) -> Cues:
        tokens = tokenize(message)
        cues = read_cues(message, tokens)
        rejected = rejected_cuisines(tokens, self.catalog.cuisine_matcher().find(tokens))
        ids = tuple(dict.fromkeys(i for span in rejected for i in span.value))
        return replace(cues, rejects=ids)

    def _understand(
        self, message: str, state: ConversationState, cues: Cues, memory: Memory
    ) -> NLUResult:
        raw = self._nlu.understand_query(message, state)
        return contextualize(raw, cues, state, memory, self.catalog)

    def _parse(self, message: str, state: ConversationState, memory: Memory):
        cues = self._cues(message)
        if self.semantic_parser is None:
            return self._understand(message, state, cues, memory), cues
        raw = self._nlu.understand_query(message, state)
        raw, cues = self.semantic_parser.repair(message, state, memory, raw, cues)
        return contextualize(raw, cues, state, memory, self.catalog), cues

    def _answer(self, message: str, blank: _Turn) -> _Outcome:
        nlu, cues = self._parse(message, blank.state, blank.memory)
        memory = blank.memory
        if cues.unapplied_filters:
            memory = replace(
                memory,
                wishes=tuple(dict.fromkeys(memory.wishes + cues.unapplied_filters)),
            )
        turn = replace(blank, nlu=nlu, cues=cues, memory=memory)

        if cues.reset and nlu.intent is IntentName.UNKNOWN:
            fresh = Memory(reply_language=turn.language)
            cleared = {"current_location_id": None, "current_cuisine_id": None}
            return replace(
                self._say(turn, ReplyKind.RESET, ResponseStatus.SUCCESS),
                memory=fresh,
                state_changes=cleared,
            )
        sample = _ANALYZE.match(message)
        if sample:
            return self._analyze_text(turn, sample.group("text"))

        open_question = self._answers_open_question(turn)
        if cues.compare or (memory.act == "compare" and open_question):
            return self._compare(turn)
        if cues.explain or (memory.act == "explain" and open_question):
            return self._explain(turn)
        turn = replace(turn, memory=replace(memory, act=None, comparison=(), compare_queue=()))

        if nlu.status is ResponseStatus.UNSUPPORTED:
            return self._unsupported(turn)

        # Leftover words may be a restaurant name ("Classic Rock Coffee").
        if nlu.restaurant_name and (nlu.confidence or 0) < 0.5 and nlu.intent in (
            IntentName.UNKNOWN,
            IntentName.RECOMMEND,
        ):  # fmt: skip
            found = self._references.guess(nlu, cues, turn.memory)
            if found.place or found.candidates:
                named = replace(nlu, intent=IntentName.SEARCH, missing_fields=(),
                                cuisine_id=None, status=ResponseStatus.SUCCESS)  # fmt: skip
                return self._about_place(replace(turn, nlu=named))

        if nlu.intent is IntentName.RECOMMEND:
            return self._recommend(self._near_focus(turn))
        if nlu.intent in (IntentName.DETAILS, IntentName.REVIEWS, IntentName.SEARCH):
            return self._about_place(turn)
        if nlu.intent is IntentName.LOCATIONS:
            return self._say(turn, ReplyKind.LOCATIONS, ResponseStatus.SUCCESS,
                             options=self._location_names(turn),
                             pending=IntentName.RECOMMEND)  # fmt: skip
        if nlu.intent is IntentName.CUISINES:
            changes = {"current_location_id": nlu.location_id} if nlu.location_id else {}
            return replace(
                self._say(turn, ReplyKind.CUISINES, ResponseStatus.SUCCESS,
                          location=self._location_name(turn),
                          options=self._cuisine_names(turn, nlu.location_id),
                          pending=IntentName.RECOMMEND),
                state_changes=changes,
            )  # fmt: skip
        for flag, kind in (
            (cues.help, ReplyKind.HELP),
            (cues.thanks, ReplyKind.THANKS),
            (cues.greeting, ReplyKind.GREETING),
        ):
            if flag:
                return self._say(turn, kind, ResponseStatus.SUCCESS)
        if cues.service:
            return replace(
                self._say(turn, ReplyKind.UNSUPPORTED_SERVICE, ResponseStatus.UNSUPPORTED),
                pending=turn.state.pending_intent,
            )
        return replace(
            self._say(turn, ReplyKind.NOT_UNDERSTOOD, ResponseStatus.INVALID_INPUT),
            pending=turn.state.pending_intent,
        )

    @staticmethod
    def _answers_open_question(turn: _Turn) -> bool:
        """A name, number or area right after "compare with which one?"."""
        nlu = turn.nlu
        if turn.cues.ordinals or turn.cues.pronoun:
            return True
        if turn.memory.candidates and nlu.location_id and (nlu.confidence or 0) < 0.9:
            return True
        return nlu.restaurant_name is not None and (
            nlu.intent is IntentName.SEARCH or (nlu.confidence or 0) < 0.5
        )

    def _analyze_text(self, turn: _Turn, text: str) -> _Outcome:
        """Live inference, used only for text that is not in the dataset."""
        try:
            if self._sentiment is None:
                raise RuntimeError("no sentiment service")
            prediction = self._sentiment.predict_sentiment(text)  # type: ignore[attr-defined]
        except Exception as exc:
            logger.warning("Live sentiment unavailable: %s", exc)
            return self._say(
                turn, ReplyKind.ANALYSIS_UNAVAILABLE, ResponseStatus.NOT_IMPLEMENTED
            )
        return self._say(
            turn, ReplyKind.TEXT_ANALYSIS, ResponseStatus.SUCCESS, prediction=prediction
        )

    # Recommendations --------------------------------------------------------------

    def _near_focus(self, turn: _Turn) -> _Turn:
        """ "A better alternative?" about one restaurant: same area, same cuisine."""
        focus, nlu = turn.memory.focus, turn.nlu
        if not (turn.cues.more and focus) or (nlu.location_id and nlu.cuisine_id):
            return turn
        if nlu.ambiguities or turn.memory.any_cuisine or (self.semantic_parser is not None and turn.cues.rejects):
            return turn
        place = self._service.get_restaurant_details(focus.place_id)
        location_id = nlu.location_id or place.location_id
        cuisine_id = nlu.cuisine_id or place.cuisine_id
        missing = tuple(
            name
            for name, value in (("cuisine_id", cuisine_id), ("location_id", location_id))
            if value is None
        )
        memory = turn.memory
        if place.place_id not in memory.shown_ids:
            memory = replace(memory, shown_ids=(*memory.shown_ids, place.place_id))
        state = replace(
            turn.state, current_location_id=location_id, current_cuisine_id=cuisine_id
        )
        nlu = replace(
            nlu, location_id=location_id, cuisine_id=cuisine_id, missing_fields=missing
        )
        return replace(turn, nlu=nlu, memory=memory, state=state)

    def _recommend(self, turn: _Turn, unknown_name: str | None = None) -> _Outcome:
        nlu, memory = turn.nlu, turn.memory
        # Narrow only an explicit Egyptian/koshary recommendation, or its follow-up.
        explicit_koshary = requested(turn.message)
        explicit_food = bool(self.catalog.cuisine_spans(turn.message))
        koshary_only = (
            nlu.cuisine_id == "egyptian"
            and not turn.cues.any_cuisine and "egyptian" not in turn.cues.rejects
            and (explicit_koshary or (
                memory.koshary_only and not explicit_food and not unknown_name
                and (turn.cues.more or turn.state.pending_intent is IntentName.RECOMMEND)
            ))
        )
        keep: dict[str, str | None] = {}
        if nlu.location_id:
            keep["current_location_id"] = nlu.location_id
        if nlu.cuisine_id:
            keep["current_cuisine_id"] = nlu.cuisine_id
        wants_any = wants_any_cuisine(turn.cues, turn.state)
        if nlu.cuisine_id is None and (wants_any or turn.cues.rejects or unknown_name):
            keep["current_cuisine_id"] = None
        memory = replace(
            memory,
            avoid=() if nlu.cuisine_id else (turn.cues.rejects or memory.avoid),
            any_cuisine=nlu.cuisine_id is None and (wants_any or memory.any_cuisine),
            candidates=(),
            alternative_to=unknown_name or memory.alternative_to,
            koshary_only=koshary_only,
        )
        turn = replace(turn, memory=memory)

        question = self._clarify_filters(turn, unknown_name)
        if question is not None:
            return replace(question, state_changes=keep)
        assert nlu.location_id is not None

        same_search = (
            nlu.location_id == turn.state.current_location_id
            and nlu.cuisine_id == turn.state.current_cuisine_id
            and koshary_only == read_memory(turn.state).koshary_only
        )
        skip = set(memory.shown_ids) if turn.cues.more and same_search else set()
        wanted = nlu.top_k or DEFAULT_TOP_K
        # The contract has no "exclude" option, so ask for enough to skip what
        # was already shown. The engine's order is kept untouched.
        result = self._service.recommend_restaurants(
            nlu.location_id, nlu.cuisine_id,
            _MAX_FETCH if memory.avoid or koshary_only else min(wanted + len(skip), _MAX_FETCH),
        )  # fmt: skip
        if result.status is not ResponseStatus.SUCCESS:
            return replace(self._failed_search(turn, result), state_changes=keep)

        items = tuple(
            i
            for i in result.items
            if i.restaurant.place_id not in skip
            and i.restaurant.cuisine_id not in memory.avoid
            and (not koshary_only or name_matches(i.restaurant.title))
        )
        items = items[:wanted]
        scope = {
            "location": self._location_name(turn),
            "cuisine": ("كشري" if turn.language == "ar" else "Koshary") if koshary_only else self._cuisine_name(turn),
            "name_matched_food": koshary_only,
            "unknown_name": unknown_name,
            "alternative_to": memory.alternative_to,
        }
        shown = replace(result, items=items)
        if not items:
            areas = tuple(
                self.catalog.location_label(i, turn.language)
                for i in (self.catalog.areas_serving(nlu.cuisine_id) if nlu.cuisine_id else ())
                if i != nlu.location_id and not koshary_only
            )
            kind = ReplyKind.NO_MORE if skip else ReplyKind.NO_MATCH
            return replace(
                self._say(turn, kind, ResponseStatus.SUCCESS, options=areas, **scope,
                          pending=IntentName.RECOMMEND),
                recommendations=shown,
                state_changes=keep,
                memory=memory if skip else replace(memory, last_results=(), focus=None),
            )  # fmt: skip
        places = tuple(_ref(i.restaurant) for i in items)
        ranks = self._ranks(nlu.location_id, nlu.cuisine_id)
        profiles = tuple(
            self._profile(i.restaurant, turn.language, ranks.get(i.restaurant.place_id),
                          self._cuisine_name(turn))
            for i in items
        )  # fmt: skip
        narrower = (
            self.catalog.narrower_food(turn.message, nlu.cuisine_id, turn.language)
            if nlu.cuisine_id and not koshary_only
            else None
        )
        memory = replace(
            memory,
            last_results=places,
            focus=places[0] if len(places) == 1 else None,
            shown_ids=tuple(skip) + tuple(p.place_id for p in places),
            wishes=(),
            alternative_to=None,
        )
        return replace(
            self._say(turn, ReplyKind.RECOMMENDATIONS, ResponseStatus.SUCCESS, **scope,
                      restaurants=tuple(i.restaurant for i in items), profiles=profiles,
                      count=wanted, narrower=narrower,
                      further_down=bool(skip) and items[0].rank > 1,
                      unapplied_filters=turn.memory.wishes),
            recommendations=shown,
            memory=memory,
            state_changes=keep,
        )  # fmt: skip

    def _clarify_filters(
        self, turn: _Turn, unknown_name: str | None = None
    ) -> _Outcome | None:
        nlu = turn.nlu
        ask = lambda kind, **facts: self._say(  # noqa: E731
            turn, kind, ResponseStatus.PARTIAL, pending=IntentName.RECOMMEND, **facts
        )
        first = nlu.missing_fields[0] if nlu.missing_fields else None
        if first == "location_id":
            if nlu.ambiguities:
                names = self._translate(nlu.ambiguities, turn, "location")
                return ask(ReplyKind.ASK_WHICH_LOCATION, options=names)
            return ask(ReplyKind.ASK_LOCATION, options=self._location_names(turn),
                       cuisine=self._cuisine_name(turn),
                       unknown_name=unknown_name)  # fmt: skip
        if first == "cuisine_id":
            if nlu.ambiguities:
                names = self._translate(nlu.ambiguities, turn, "cuisine")
                return ask(ReplyKind.ASK_WHICH_CUISINE, options=names)
            return ask(ReplyKind.ASK_CUISINE, location=self._location_name(turn),
                       unknown_name=unknown_name,
                       options=self._cuisine_names(turn, nlu.location_id))  # fmt: skip
        return None

    def _failed_search(self, turn: _Turn, result: RecommendationResponse) -> _Outcome:
        error = result.error
        if result.status is ResponseStatus.UNSUPPORTED and error is not None:
            if error.code is ErrorCode.UNSUPPORTED_CUISINE:
                outcome = self._say(
                    turn, ReplyKind.UNSUPPORTED_CUISINE, ResponseStatus.UNSUPPORTED,
                    cuisine=self._cuisine_name(turn), pending=IntentName.RECOMMEND,
                    options=self._cuisine_names(turn, turn.nlu.location_id),
                )  # fmt: skip
            else:
                outcome = self._say(
                    turn, ReplyKind.UNSUPPORTED_LOCATION, ResponseStatus.UNSUPPORTED,
                    options=self._location_names(turn), pending=IntentName.RECOMMEND,
                )  # fmt: skip
        else:
            logger.error("Recommendation failed: %s %s", result.status, error)
            kind = (
                ReplyKind.DATA_UNAVAILABLE
                if result.status is ResponseStatus.INTERNAL_ERROR
                else ReplyKind.PROBLEM
            )
            outcome = self._say(turn, kind, result.status)
        return replace(outcome, recommendations=result, error=_public(error))

    def _unsupported(self, turn: _Turn) -> _Outcome:
        error = turn.nlu.error
        mention = str(error.details.get("mention") or "") if error else ""
        keep: dict[str, str | None] = {}
        if error is not None and error.code is ErrorCode.UNSUPPORTED_CUISINE:
            kind, options = ReplyKind.UNSUPPORTED_CUISINE, self._cuisine_names(
                turn, turn.nlu.location_id or turn.state.current_location_id
            )
            if turn.nlu.location_id:
                keep["current_location_id"] = turn.nlu.location_id
        else:
            kind, options = ReplyKind.UNSUPPORTED_LOCATION, self._location_names(turn)
            if turn.nlu.cuisine_id:
                keep["current_cuisine_id"] = turn.nlu.cuisine_id
        return replace(
            self._say(turn, kind, ResponseStatus.UNSUPPORTED, options=options,
                      mention=mention or None, pending=IntentName.RECOMMEND),
            error=error,
            state_changes=keep,
        )  # fmt: skip

    # One restaurant -----------------------------------------------------------------

    def _about_place(self, turn: _Turn) -> _Outcome:
        found = self._references.resolve(turn.nlu, turn.cues, turn.memory)
        if found.place is not None:
            return self._show_place(turn, found.place)
        if found.candidates:
            return self._ask_which(turn, found)
        if found.out_of_range is not None:
            return self._out_of_range(turn, found.out_of_range, turn.nlu.intent)
        if found.unknown_name is not None:
            return self._offer_alternative(turn, found.unknown_name)
        return self._say(turn, ReplyKind.ASK_RESTAURANT, ResponseStatus.PARTIAL,
                         pending=turn.nlu.intent)  # fmt: skip

    def _ask_which(
        self, turn: _Turn, found: Reference, unknown_name: str | None = None
    ) -> _Outcome:
        records = (found.records or self._records(found.candidates))[:MAX_LISTED]
        names = self._distinct_names(records, turn.language)
        is_reviews = turn.nlu.intent is IntentName.REVIEWS
        outcome = self._say(
            turn, ReplyKind.ASK_WHICH_RESTAURANT, ResponseStatus.PARTIAL,
            options=names, restaurants=records,
            profiles=tuple(self._brief(r, turn.language) for r in records),
            total=len(found.candidates), other_area=found.other_area,
            location=self._location_name(turn), unknown_name=unknown_name,
            pending=IntentName.REVIEWS if is_reviews else IntentName.DETAILS,
        )  # fmt: skip
        memory = replace(
            turn.memory,
            candidates=tuple(_ref(r) for r in records),
            aspects=turn.cues.aspects or turn.memory.aspects,
            review_filter=turn.cues.review_filter or turn.memory.review_filter,
        )
        nlu = replace(turn.nlu, ambiguities=names, status=ResponseStatus.PARTIAL)
        return replace(outcome, memory=memory, nlu=nlu)

    def _out_of_range(
        self, turn: _Turn, size: int, pending: IntentName | None
    ) -> _Outcome:
        memory = replace(
            turn.memory,
            candidates=turn.memory.candidates or turn.memory.last_results,
            aspects=turn.cues.aspects or turn.memory.aspects,
        )
        outcome = self._say(turn, ReplyKind.OUT_OF_RANGE, ResponseStatus.PARTIAL,
                            count=size, pending=pending)  # fmt: skip
        return replace(outcome, memory=memory)

    def _offer_alternative(self, turn: _Turn, name: str) -> _Outcome:
        """Unknown restaurant: say so, then collect what is missing for alternatives.

        An area given earlier is reused. A cuisine given earlier belonged to
        another request, so only one named in this message counts as known.
        """
        spans = self.catalog.cuisine_spans(turn.message)
        cuisines = {i for span in spans for i in span.value}
        cuisine_id = cuisines.pop() if len(cuisines) == 1 else None
        location_id = turn.nlu.location_id or turn.state.current_location_id
        missing = tuple(
            field
            for field, value in (("cuisine_id", cuisine_id), ("location_id", location_id))
            if value is None
        )
        nlu = NLUResult(
            intent=IntentName.RECOMMEND, location_id=location_id, cuisine_id=cuisine_id,
            restaurant_name=name, confidence=turn.nlu.confidence, missing_fields=missing,
            status=ResponseStatus.PARTIAL if missing else ResponseStatus.SUCCESS,
        )  # fmt: skip
        memory = replace(
            turn.memory, any_cuisine=False, shown_ids=(), focus=None, last_results=(),
            aspects=(), review_filter=None, koshary_only=False,
        )  # fmt: skip
        outcome = self._recommend(replace(turn, nlu=nlu, memory=memory), unknown_name=name)
        error = ErrorDetail(ErrorCode.PLACE_NOT_FOUND, "No restaurant matches this name",
                            field="restaurant_name")  # fmt: skip
        status = ResponseStatus.NOT_FOUND if missing else outcome.status
        return replace(outcome, error=outcome.error or error, status=status)

    def _show_place(self, turn: _Turn, place: PlaceRef) -> _Outcome:
        answering = bool(turn.memory.candidates)
        aspects = turn.cues.aspects or (turn.memory.aspects if answering else ())
        wanted = turn.cues.review_filter or (
            turn.memory.review_filter if answering else None
        )
        record = self._service.get_restaurant_details(place.place_id)
        memory = replace(
            turn.memory, focus=_ref(record), candidates=(), aspects=(), review_filter=None
        )
        turn = replace(turn, memory=memory,
                       nlu=replace(turn.nlu, restaurant_name=record.title,
                                   missing_fields=(), ambiguities=(),
                                   status=ResponseStatus.SUCCESS))  # fmt: skip
        reviews = self._service.get_restaurant_reviews(place.place_id)
        profile = self._evidence.profile(
            record, turn.language, reviews=reviews,
            area=self._area_label(record, turn.language),
            cuisine=self._food_label(record, turn.language),
        )  # fmt: skip
        if turn.nlu.intent is not IntentName.REVIEWS:
            return self._say(turn, ReplyKind.DETAILS, ResponseStatus.SUCCESS,
                             restaurant=record, profiles=(profile,),
                             reviews=() if set(aspects) - {"general", "rating"} else profile.excerpts,
                             aspects=tuple(a for a in aspects if a != "general"))  # fmt: skip
        shown: tuple[ReviewRecord, ...] = tuple(reviews)
        basis = None
        if wanted and reviews:
            shown, basis = filter_reviews(reviews, wanted)
        shown = unique_texts(tuple(r for r in shown if review_text(r)))
        if not wanted and profile.sentiment.enough:
            shown = group_by_opinion(shown)
        low_star: tuple[ReviewRecord, ...] = ()
        if wanted == "negative" and basis == "predictions":
            # The customer's stars are separate evidence the model may have missed.
            listed = {review_text(r).casefold() for r in shown}
            low_star = unique_texts(tuple(
                r for r in reviews
                if review_text(r) and review_text(r).casefold() not in listed
                and r.original_rating in (1, 2)
            ))  # fmt: skip
        return self._say(
            turn, ReplyKind.REVIEWS, ResponseStatus.SUCCESS, restaurant=record,
            profiles=(profile,), reviews=shown + low_star, low_star=len(low_star),
            review_filter=wanted, filter_basis=basis,
        )  # fmt: skip

    # Explanation and comparison ------------------------------------------------------

    def _explain(self, turn: _Turn) -> _Outcome:
        memory = replace(turn.memory, act="explain")
        turn = replace(turn, memory=memory)
        if turn.nlu.restaurant_name or turn.cues.ordinals or memory.candidates:
            found = self._references.resolve(turn.nlu, turn.cues, memory)
            if found.place is not None:
                return self._explain_place(turn, found.place)
            if found.candidates:
                return self._ask_which(turn, found)
            if found.out_of_range is not None:
                return self._out_of_range(turn, found.out_of_range, IntentName.DETAILS)
            if found.unknown_name is not None:
                return self._offer_alternative(
                    replace(turn, memory=replace(memory, act=None)), found.unknown_name
                )
        # "Why this one?" after a list is about the top pick, named in the reply.
        place = memory.focus or (memory.last_results[0] if memory.last_results else None)
        if place is None:
            return self._say(turn, ReplyKind.ASK_RESTAURANT, ResponseStatus.PARTIAL,
                             pending=IntentName.DETAILS)  # fmt: skip
        return self._explain_place(turn, place)

    def _explain_place(self, turn: _Turn, place: PlaceRef) -> _Outcome:
        record = self._service.get_restaurant_details(place.place_id)
        state = turn.state
        rank, cuisine = None, self._food_label(record, turn.language)
        if record.location_id:
            # Explain the list the user saw; otherwise the restaurant's own category.
            searches = [(record.location_id, record.cuisine_id)]
            if record.location_id == state.current_location_id:
                searches.insert(0, (record.location_id, state.current_cuisine_id))
            for location_id, cuisine_id in searches:
                rank = self._ranks(location_id, cuisine_id).get(record.place_id)
                if rank is not None:
                    cuisine = (
                        self.catalog.cuisine_label(cuisine_id, turn.language)
                        if cuisine_id
                        else None
                    )
                    break
        profile = self._profile(record, turn.language, rank, cuisine)
        memory = replace(turn.memory, act=None, focus=_ref(record), candidates=())
        outcome = self._say(
            turn, ReplyKind.EXPLANATION, ResponseStatus.SUCCESS, restaurant=record,
            profiles=(profile,), reviews=profile.excerpts,
        )  # fmt: skip
        return replace(outcome, memory=memory)

    def _compare(self, turn: _Turn) -> _Outcome:
        memory = turn.memory
        chosen = memory.comparison if memory.act == "compare" else ()
        if memory.act == "compare" and memory.candidates:
            found = self._references.resolve(turn.nlu, turn.cues, memory)
            if found.place is not None:
                return self._collect_comparison(
                    turn, (*chosen, found.place), memory.compare_queue
                )
        if turn.cues.ordinals and memory.last_results and not turn.cues.both:
            for ordinal in turn.cues.ordinals:
                found = self._references.by_position(ordinal, memory.last_results)
                if found.place is None:
                    return self._out_of_range(turn, found.out_of_range or 0, None)
                chosen = (*chosen, found.place)
            if len(chosen) == 1 and memory.focus and memory.focus != chosen[0]:
                chosen = (memory.focus, *chosen)
            return self._collect_comparison(turn, chosen, ())
        names = () if turn.cues.both else _compared_names(turn.message)
        if names:
            if len(names) == 1 and not chosen and memory.focus:
                chosen = (memory.focus,)
            return self._collect_comparison(turn, chosen, names)
        if not chosen and len(memory.last_results) >= 2:
            first = memory.focus or memory.last_results[0]
            others = [p for p in memory.last_results if p != first]
            chosen = (first, others[0])
        elif not chosen and memory.focus:
            chosen = (memory.focus,)
        return self._collect_comparison(turn, chosen, ())

    def _collect_comparison(
        self, turn: _Turn, chosen: tuple[PlaceRef, ...], queue: tuple[str, ...]
    ) -> _Outcome:
        unknown = None
        while queue:
            name, queue = queue[0], queue[1:]
            found = self._references.by_name(
                name, turn.nlu.location_id, turn.memory.last_results
            )
            if found.place is not None:
                chosen = (*chosen, found.place)
            elif found.candidates:
                memory = replace(turn.memory, act="compare", comparison=chosen,
                                 compare_queue=queue)  # fmt: skip
                return self._ask_which(replace(turn, memory=memory), found, unknown)
            else:
                unknown = name
        chosen = tuple(dict.fromkeys(chosen))[:MAX_COMPARED]
        profiles = tuple(
            self._profile(self._service.get_restaurant_details(p.place_id), turn.language)
            for p in chosen
        )
        if len(chosen) < 2:
            memory = replace(turn.memory, act="compare", comparison=chosen,
                             compare_queue=(), candidates=())  # fmt: skip
            others = tuple(p.title for p in memory.last_results if p not in chosen)
            outcome = self._say(
                turn, ReplyKind.ASK_COMPARISON, ResponseStatus.PARTIAL, profiles=profiles,
                options=others if chosen else (), unknown_name=unknown,
            )  # fmt: skip
            return replace(outcome, memory=memory)
        memory = replace(turn.memory, act=None, comparison=(), compare_queue=(),
                         candidates=(), last_results=chosen, focus=None)  # fmt: skip
        outcome = self._say(turn, ReplyKind.COMPARISON, ResponseStatus.SUCCESS,
                            profiles=profiles, unknown_name=unknown,
                            restaurants=tuple(p.place for p in profiles))  # fmt: skip
        return replace(outcome, memory=memory)

    def _ranks(self, location_id: str, cuisine_id: str | None) -> dict[str, RankFacts]:
        try:
            return self._evidence.ranking(location_id, cuisine_id)
        except Exception as exc:  # an explanation is optional, the answer is not
            logger.warning("Ranking explanation unavailable: %s", exc)
            return {}

    def _profile(
        self, record: RestaurantRecord, language: str,
        rank: RankFacts | None = None, cuisine: str | None = None,
    ) -> PlaceProfile:  # fmt: skip
        return self._evidence.profile(
            record, language, rank=rank, area=self._area_label(record, language),
            cuisine=cuisine or (None if rank else self._food_label(record, language)),
        )  # fmt: skip

    def _brief(self, record: RestaurantRecord, language: str) -> PlaceProfile:
        """Name, area and rating only: enough to choose between branches."""
        return PlaceProfile(
            record, self._evidence.summary(record.place_id, ()),
            area=self._area_label(record, language),
            cuisine=self._food_label(record, language),
        )  # fmt: skip

    def _area_label(self, record: RestaurantRecord, language: str) -> str | None:
        value = record.location_id
        return self.catalog.location_label(value, language) if value else None

    def _food_label(self, record: RestaurantRecord, language: str) -> str | None:
        value = record.cuisine_id
        return self.catalog.cuisine_label(value, language) if value else None

    def _distinct_names(
        self, records: tuple[RestaurantRecord, ...], language: str
    ) -> tuple[str, ...]:
        """Branches share titles: add the area, and the address if that is not enough."""
        names = []
        for record in records:
            area = self._area_label(record, language)
            twins = [
                r for r in records
                if r.title == record.title and r.location_id == record.location_id
            ]  # fmt: skip
            extra = [area] if area else []
            if (len(twins) > 1 or not area) and record.address:
                extra.append(record.address)
            joiner = "، " if language == "ar" else ", "
            names.append(f"{record.title} ({joiner.join(extra)})" if extra else record.title)
        return tuple(names)

    def _records(self, places: tuple[PlaceRef, ...]) -> tuple[RestaurantRecord, ...]:
        return tuple(self._service.get_restaurant_details(p.place_id) for p in places)

    # Shared helpers -------------------------------------------------------------------

    def _guarded(self, turn: _Turn, work) -> _Outcome:  # noqa: ANN001
        """Run a step; every failure becomes a friendly reply, never a traceback."""
        try:
            return work()
        except NotImplementedError:
            logger.warning("A required module is not connected yet")
            kind, status, code = (
                ReplyKind.NOT_CONNECTED,
                ResponseStatus.NOT_IMPLEMENTED,
                ErrorCode.NOT_IMPLEMENTED,
            )
        except (FileNotFoundError, sqlite3.Error) as exc:
            logger.error("Restaurant data unavailable: %s", exc)
            kind, status, code = (
                ReplyKind.DATA_UNAVAILABLE,
                ResponseStatus.INTERNAL_ERROR,
                ErrorCode.INTERNAL_ERROR,
            )
        except ContractError as exc:
            logger.warning("Contract error: %s", exc)
            not_found = exc.detail.code in (
                ErrorCode.PLACE_NOT_FOUND,
                ErrorCode.REVIEW_NOT_FOUND,
            )
            kind, code = ReplyKind.PROBLEM, exc.detail.code
            status = (
                ResponseStatus.NOT_FOUND if not_found else ResponseStatus.INVALID_INPUT
            )
        except Exception:
            logger.exception("Unexpected failure while answering")
            kind, status, code = (
                ReplyKind.PROBLEM,
                ResponseStatus.INTERNAL_ERROR,
                ErrorCode.INTERNAL_ERROR,
            )
        error = ErrorDetail(code, "The request could not be completed")
        return replace(self._say(turn, kind, status), error=error)

    def _complete(
        self,
        message: str,
        state: ConversationState,
        outcome: _Outcome,
        traces: list[RouteTrace],
    ) -> TurnResult:
        response = ChatbotResponse(
            status=outcome.status,
            message=self._responder.respond(outcome.facts),
            nlu=outcome.nlu,
            recommendations=outcome.recommendations,
            restaurant=outcome.facts.restaurant,
            reviews=outcome.facts.reviews,
            error=outcome.error,
        )
        updated = replace(state, pending_intent=outcome.pending, **outcome.state_changes)
        updated = write_memory(updated, outcome.memory)
        updated = append_turn(
            updated, message[:MAX_MESSAGE_LENGTH], outcome.nlu, response
        )
        return TurnResult(response, updated, outcome.facts, tuple(traces))

    @staticmethod
    def _say(
        turn: _Turn,
        kind: ReplyKind,
        status: ResponseStatus,
        *,
        pending: IntentName | None = None,
        **facts: object,
    ) -> _Outcome:
        return _Outcome(
            facts=Facts(kind=kind, language=turn.language, **facts),  # type: ignore[arg-type]
            status=status,
            memory=turn.memory,
            nlu=turn.nlu,
            pending=pending,
        )

    @staticmethod
    def _reply_language(text: str, state: ConversationState, memory: Memory) -> str:
        chosen = language_preference(state)
        if chosen:
            return chosen
        detected = detect_language(text).value
        if detected in ("ar", "mixed", "arabizi"):
            return "ar"
        # "pizza" or "2" says nothing about the language of the conversation.
        if memory.reply_language and (detected != "en" or len(tokenize(text)) <= 2):
            return memory.reply_language
        return "en" if detected == "en" else "ar"

    def _location_name(self, turn: _Turn) -> str | None:
        value = turn.nlu.location_id
        return self.catalog.location_label(value, turn.language) if value else None

    def _cuisine_name(self, turn: _Turn) -> str | None:
        value = turn.nlu.cuisine_id
        return self.catalog.cuisine_label(value, turn.language) if value else None

    def _location_names(self, turn: _Turn) -> tuple[str, ...]:
        return tuple(
            self.catalog.location_label(o.location_id, turn.language)
            for o in self.catalog.locations()
        )

    def _cuisine_names(self, turn: _Turn, location_id: str | None) -> tuple[str, ...]:
        return tuple(
            self.catalog.cuisine_label(o.cuisine_id, turn.language)
            for o in self.catalog.cuisines(location_id)
        )

    def _translate(
        self, names: tuple[str, ...], turn: _Turn, what: str
    ) -> tuple[str, ...]:
        """NLU ambiguities are English labels; show them in the reply language."""
        if what == "location":
            pairs = {
                self.catalog.location_label(o.location_id, "en"): o.location_id
                for o in self.catalog.locations()
            }
            label = self.catalog.location_label
        else:
            pairs = {
                self.catalog.cuisine_label(o.cuisine_id, "en"): o.cuisine_id
                for o in self.catalog.cuisines()
            }
            label = self.catalog.cuisine_label
        return tuple(
            label(pairs[name], turn.language) if name in pairs else name
            for name in names
        )


class ChatSession:
    """Convenience wrapper for one user: remembers the state between messages."""

    def __init__(self, engine: ChatbotEngine, state: ConversationState | None = None):
        self._engine = engine
        self.state = state or new_conversation()

    def send(self, message: str) -> TurnResult:
        result = self._engine.converse(message, self.state)
        self.state = result.state
        return result


def _ref(record: RestaurantRecord) -> PlaceRef:
    return PlaceRef(record.place_id, record.title)


def _compared_names(message: str) -> tuple[str, ...]:
    """ "Compare KFC and Hardee's" -> ("KFC", "Hardee's")."""
    tokens = tokenize(message)
    text = message
    for span in reversed(_COMPARE_WORDS.find(tokens)):
        start, end = tokens[span.start].start, tokens[span.end - 1].end
        text = f"{text[:start]} , {text[end:]}"  # also splits "A vs B"
    names = []
    for part in _JOINERS.split(text):
        words = list(tokenize(part))
        while words and words[0].forms & FILLERS:
            words.pop(0)
        while words and words[-1].forms & FILLERS:
            words.pop()
        if any(not w.norm.isdigit() for w in words):
            names.append(part[words[0].start : words[-1].end])
    return tuple(names)


def _public(error: ErrorDetail | None) -> ErrorDetail | None:
    """Keep the typed code but drop internal wording."""
    if error is None:
        return None
    return ErrorDetail(error.code, "The request could not be completed", error.field)
