"""Public chatbot interface owned by Ali."""

from __future__ import annotations

from ..contracts import (
    ChatbotResponse,
    ChatbotService,
    ConversationState,
    NLUResult,
)
from .bootstrap import (
    Application,
    BackendNotReadyError,
    create_application,
    default_application,
)
from .engine import ChatbotEngine, ChatSession, TurnResult
from .state import new_conversation


def understand_query(
    message: str, conversation_state: ConversationState
) -> NLUResult:
    """Understand one message using the real modules.

    Raises ``BackendNotReadyError`` (a ``NotImplementedError``) until the
    recommendation module is integrated; mock data is never used silently.
    """
    return default_application().engine.understand_query(message, conversation_state)


def process_message(
    message: str, conversation_state: ConversationState
) -> ChatbotResponse:
    """Answer one message using the real modules.

    ``ChatbotResponse`` has no state field, so multi-turn callers should use
    ``ChatbotEngine.converse`` or ``ChatSession``, which also return the state.
    """
    return default_application().engine.process_message(message, conversation_state)


__all__ = [
    "Application",
    "BackendNotReadyError",
    "ChatSession",
    "ChatbotEngine",
    "ChatbotService",
    "TurnResult",
    "create_application",
    "default_application",
    "new_conversation",
    "understand_query",
    "process_message",
]
