"""Public chatbot interface owned by Ali."""

from __future__ import annotations

from ..contracts import (
    ChatbotResponse,
    ChatbotService,
    ConversationState,
    NLUResult,
)


def understand_query(
    message: str, conversation_state: ConversationState
) -> NLUResult:
    raise NotImplementedError(
        "Ali owns the chatbot implementation; use the shared mock fixture "
        "until feature/chatbot is integrated."
    )


def process_message(
    message: str, conversation_state: ConversationState
) -> ChatbotResponse:
    raise NotImplementedError(
        "Ali owns the chatbot implementation; use the shared mock fixture "
        "until feature/chatbot is integrated."
    )


__all__ = [
    "ChatbotService",
    "understand_query",
    "process_message",
]
