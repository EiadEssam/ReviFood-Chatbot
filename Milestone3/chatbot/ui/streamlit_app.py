"""Revifood interface: draws the conversation and forwards input to the engine.

Start it with ``py -m streamlit run Milestone3/chatbot/app.py``.
"""

from __future__ import annotations

import logging
import os
from functools import partial
from html import escape
from pathlib import Path
from typing import Callable

import streamlit as st

from ...contracts import ReviewRecord
from .. import Application, TurnResult, create_application, new_conversation
from ..evidence import PlaceProfile
from ..responses import ReplyKind
from ..state import PlaceRef, set_language_preference
from . import components as ui
from .art import art_css
from .strings import HOME_CUISINES, text

logger = logging.getLogger(__name__)
STYLES = Path(__file__).with_name("styles.css")
REVIEWS_SHOWN = 4
# Arabic prompt box. Streamlit lays this row out left-to-right even on a right-to-left
# page, so the send button is pinned to the physical left edge instead and the text
# gets matching space on the left. Physical properties on purpose.
ARABIC_INPUT = """
.stApp [data-testid="stChatInput"] > div { position: relative; }
.stApp [data-testid="stChatInput"] > div > div:last-child {
  position: absolute; top: 0; bottom: 0; left: 0; right: auto;
}
.stApp [data-testid="stChatInput"] button {
  border-radius: 0;
  border-top-left-radius: 16px;
  border-bottom-left-radius: 16px;
}
.stApp [class*="st-key-home-input"] [data-testid="stChatInput"] button {
  border-top-left-radius: 18px;
  border-bottom-left-radius: 18px;
}
.stApp [data-testid="stChatInput"] [data-baseweb="textarea"] {
  padding-left: 3.9rem;
  padding-right: 1rem;
}
.stApp [data-testid="stChatInput"] textarea { direction: rtl; text-align: right; }
"""
K = ReplyKind


@st.cache_resource(show_spinner=False)
def load_application(mode: str) -> Application:
    """One engine per mode. It holds no conversation, so sharing it is safe."""
    return create_application(mode)  # type: ignore[arg-type]


def html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


# Session ------------------------------------------------------------------------


def start_session() -> None:
    session = st.session_state
    if "turns" not in session:
        session.language = "en"
        session.view = "home"
        fresh_conversation()


def fresh_conversation() -> None:
    st.session_state.conversation = new_conversation()
    st.session_state.turns = []  # [(what the user said, TurnResult)]


def new_chat() -> None:
    fresh_conversation()
    st.session_state.view = "home"


def show(view: str) -> None:
    st.session_state.view = view


def switch_language() -> None:
    st.session_state.language = "en" if st.session_state.language == "ar" else "ar"


def remember(message: str, result: TurnResult) -> None:
    session = st.session_state
    session.conversation = result.state
    session.turns.append((message, result))
    session.language = result.language  # the interface follows the conversation
    session.view = "chat"


def send(app: Application, message: str) -> None:
    remember(message, app.engine.converse(message, st.session_state.conversation))


def queue(message: str) -> None:
    """Button callback: only record the message. The next run answers it, so the
    page can show the message and a thinking indicator while the model works."""
    st.session_state.pending = message
    st.session_state.view = "chat"


def answer_pending(app: Application, language: str, message: str) -> None:
    """Draw the conversation so far, the new message and a typing indicator, then
    answer. Nothing clickable is drawn, so a second click cannot interrupt."""
    for index, (said, result) in enumerate(st.session_state.turns):
        with st.container(key=f"conversation-turn-{index}"):
            show_turn(app, index, said, result)
    html(ui.user_message(message))
    waiting = st.empty()
    waiting.markdown(ui.typing(text("thinking", language), language), unsafe_allow_html=True)
    send(app, message)
    waiting.empty()
    st.rerun()


def open_place(app: Application, action: str, profile: PlaceProfile) -> None:
    """A button on a restaurant. ``choose`` answers an open "which one?"."""
    state, language = st.session_state.conversation, st.session_state.language
    place = PlaceRef(profile.place.place_id, profile.place.title)
    if action == "choose":
        action = app.engine.action_for_choice(state)
        label = place.title
    else:
        label = text(f"said_{action}", language, name=place.title)
    # The reply uses the language on screen, as the button does.
    pinned = set_language_preference(state, language)
    result = app.engine.open_restaurant(action, place, label, pinned)
    result = TurnResult(
        result.response, set_language_preference(result.state, None), result.facts, result.traces
    )
    remember(label, result)


# Page parts -----------------------------------------------------------------------


def header(language: str) -> None:
    session = st.session_state
    with st.container(key="header"):
        html(ui.brand(language))
        if session.view == "chat":
            st.button(text("home", language), key="nav-home", on_click=show, args=("home",))
        if session.turns:
            st.button(text("new_chat", language), key="nav-new", on_click=new_chat)
        st.button(text("language", language), key="nav-language", on_click=switch_language)


def ask(app: Application, language: str, placeholder: str, key: str) -> None:
    # No max_chars: its "x/500" counter is drawn over the text, worst in Arabic.
    # The engine enforces MAX_MESSAGE_LENGTH and answers with a friendly reply.
    prompt = st.chat_input(placeholder, key=key)
    if prompt:
        queue(prompt)
        st.rerun()


def chips(
    group: str, labels: tuple[str, ...], on_click: Callable[[str], None]
) -> None:
    if not labels:
        return
    with st.container(key=f"chips-{group}"):
        for n, label in enumerate(labels):
            st.button(label, key=f"chip-{group}-{n}", on_click=on_click, args=(label,))


def home(app: Application, language: str) -> None:
    html(ui.hero(language))
    with st.container(key="home-input"):
        ask(app, language, text("craving", language), "home-prompt")
    chips(
        "home",
        tuple(
            arabic if language == "ar" else english
            for cuisine_id, english, arabic in HOME_CUISINES
            if app.engine.catalog.has_cuisine(cuisine_id)
        ),
        queue,
    )
    for column, name in zip(st.columns(3), ("find", "real", "versus")):
        with column:
            st.button(
                text(name, language),
                key=f"go-{name}",
                on_click=queue,
                args=(text(f"{name}_says", language),),
            )
            html(ui.note(text(f"{name}_note", language)))
    if st.session_state.turns:
        st.button(
            text("continue", language), key="chip-continue", on_click=show, args=("chat",)
        )
    with st.container(key="footer-meta"):
        with st.expander(text("under_hood", language)):
            models_panel(app, language)


def models_panel(app: Application, language: str) -> None:
    turns = st.session_state.turns
    for spec in app.registry.specs():
        covers = ", ".join(sorted(spec.languages)) or "all languages"
        html(
            f'<div class="rv-route" dir="ltr"><b>{escape(spec.model_id)}</b>'
            f"<span>{escape(f'{spec.task}, {covers}. {spec.description}')}</span></div>"
        )
    if turns:
        html(f'<p class="rv-label">{text("last_route", language)}</p>')
        for trace in turns[-1][1].traces:
            steps = ", ".join(
                f"{a.model_id} {a.outcome} ({a.milliseconds:.0f} ms)" for a in trace.attempts
            )
            html(
                f'<div class="rv-route" dir="ltr"><b>{escape(trace.task)}</b>'
                f"<span>{escape(steps)}</span></div>"
            )


# Conversation -----------------------------------------------------------------------


def place_actions(
    app: Application, key: str, profile: PlaceProfile, language: str, names: tuple[str, ...]
) -> None:
    labels = {"reviews": "more_reviews"}
    with st.container(key=f"actions-{key}"):
        for name in names:
            st.button(
                text(labels.get(name, name), language),
                key=f"act-{key}-{name}",
                on_click=open_place,
                args=(app, name, profile),
            )


def review_list(
    reviews: tuple[ReviewRecord, ...], language: str, labelled: bool
) -> None:
    for review in reviews:
        html(ui.review_quote(review, language, labelled=labelled))


def evidence_panel(profile: PlaceProfile, language: str) -> None:
    if not profile.excerpts:
        return
    with st.expander(text("read", language)):
        review_list(profile.excerpts, language, profile.sentiment.enough)


def show_turn(app: Application, index: int, message: str, result: TurnResult) -> None:
    facts, language, reply = result.facts, result.language, result.response.message
    html(ui.user_message(message))
    has_card = facts.kind in (K.DETAILS, K.ASK_WHICH_RESTAURANT, K.EXPLANATION)
    # The card repeats the remaining lines, so the bubble keeps the first one.
    html(ui.bot_message(reply.split("\n")[0] if has_card else reply, language))

    if facts.kind is K.RECOMMENDATIONS:
        for n, profile in enumerate(facts.profiles, 1):
            with st.container(key=f"pick-{index}-{n}"):
                html(ui.place_card(profile, language, n))
                place_actions(app, f"{index}-{n}", profile, language,
                              ("reviews", "details", "compare", "explain"))  # fmt: skip
                evidence_panel(profile, language)
    elif facts.kind is K.ASK_WHICH_RESTAURANT:
        for n, profile in enumerate(facts.profiles, 1):
            html(ui.choice_row(n, profile, language))
            place_actions(app, f"{index}-{n}", profile, language, ("choose",))
    elif facts.kind is K.COMPARISON:
        html(ui.comparison(facts.profiles, language))
        for n, profile in enumerate(facts.profiles, 1):
            if profile.excerpts:
                with st.expander(f"{text('read', language)}: {profile.place.title}"):
                    review_list(profile.excerpts, language, profile.sentiment.enough)
            place_actions(app, f"{index}-{n}", profile, language, ("reviews", "details"))
    elif facts.kind is K.EXPLANATION and facts.profile:
        if facts.profile.rank is not None:
            html(ui.bot_message(reply.split("\n")[-1], language))
        html(ui.place_card(facts.profile, language))
        evidence_panel(facts.profile, language)
        place_actions(app, f"{index}-1", facts.profile, language, ("reviews", "details", "compare"))
    elif facts.kind is K.DETAILS and facts.profile:
        if facts.aspects:
            html(ui.contact(facts.profile.place, language, facts.aspects))
        else:
            html(ui.place_card(facts.profile, language))
            html(ui.contact(facts.profile.place, language))
            evidence_panel(facts.profile, language)
        place_actions(app, f"{index}-1", facts.profile, language, ("reviews", "compare", "explain"))
    elif facts.kind is K.REVIEWS and facts.profile:
        labelled = facts.profile.sentiment.enough
        review_list(facts.reviews[:REVIEWS_SHOWN], language, labelled)
        rest = facts.reviews[REVIEWS_SHOWN:]
        if rest:
            with st.expander(text("show_rest", language, n=len(rest))):
                review_list(rest, language, labelled)


def quick_replies(result: TurnResult) -> tuple[str, ...]:
    """Suggested next messages. Each one is a normal message to the chatbot."""
    facts, language = result.facts, result.language
    say = partial(text, language=language)
    if facts.kind is K.ASK_CUISINE:
        return (*facts.options, say("any_cuisine"))
    if facts.kind in (K.NO_MATCH, K.NO_MORE):
        return (*facts.options, say("any_cuisine"), say("other_areas"))
    if facts.kind in (
        K.ASK_LOCATION, K.ASK_WHICH_LOCATION, K.ASK_WHICH_CUISINE, K.ASK_COMPARISON,
        K.UNSUPPORTED_LOCATION, K.UNSUPPORTED_CUISINE, K.LOCATIONS, K.CUISINES,
    ):  # fmt: skip
        return facts.options
    if facts.kind is K.RECOMMENDATIONS:
        several = (say("compare_two"),) if len(facts.profiles) > 1 else ()
        return (say("another"), *several, say("other_areas"))
    if facts.kind in (K.DETAILS, K.EXPLANATION, K.REVIEWS) and facts.profile:
        ask_more = facts.profile.written_reviews and facts.review_filter != "negative"
        return (*((say("complaints"),) if ask_more else ()), say("another"))
    if facts.kind in (K.GREETING, K.HELP, K.NOT_UNDERSTOOD, K.UNSUPPORTED_SERVICE, K.THANKS, K.RESET):
        return (say("find_says"), say("real_says"), say("versus_says"))
    return ()


def chat(app: Application, language: str) -> None:
    turns = st.session_state.turns
    for index, (message, result) in enumerate(turns):
        with st.container(key=f"conversation-turn-{index}"):
            show_turn(app, index, message, result)
    if turns:
        chips(f"turn{len(turns)}", quick_replies(turns[-1][1]), queue)
    ask(app, language, text("reply", language), "chat-prompt")


def data_unavailable(language: str) -> None:
    html(f'<div class="rv-hero"><div class="rv-name">{text("data_title", language)}</div></div>')
    st.write(text("data_body", language))
    st.button(text("try_again", language), key="chip-retry")


def main() -> None:
    st.set_page_config(page_title="Revifood", page_icon="🍽️", layout="centered")
    start_session()
    language = st.session_state.language
    direction = "rtl" if language == "ar" else "ltr"
    html(
        f"<style>{STYLES.read_text(encoding='utf-8')}\n{art_css()}\n"
        '.stApp [data-testid="stMainBlockContainer"], '
        f'.stApp [data-testid="stChatInput"] {{ direction: {direction}; }}\n'
        f"{ARABIC_INPUT if language == 'ar' else ''}</style>"
    )
    mode = "mock" if os.environ.get("REVIFOOD_MODE") == "mock" else "real"
    header(language)
    try:
        app = load_application(mode)
        app.engine.catalog.cuisines()
    except Exception:  # missing or unreadable database; details go to the log
        logger.exception("Restaurant data could not be loaded")
        data_unavailable(language)
        return
    if mode == "mock":
        html(ui.mock_banner(language))
    pending = st.session_state.pop("pending", None)
    if pending is not None:
        answer_pending(app, language, pending)
        return
    if st.session_state.view == "chat" and st.session_state.turns:
        chat(app, language)
    else:
        home(app, language)
