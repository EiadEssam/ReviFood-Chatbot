"""Routes a reply through any number of responders, guarded by the facts."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..routing import ModelGateway, NoModelAvailableError, RouteContext, Task
from .facts import Facts
from .grounding import find_violations
from .templates import TemplateResponder


class UngroundedReplyError(ValueError):
    """The reply states something the facts do not contain."""


@runtime_checkable
class Responder(Protocol):
    def respond(self, facts: Facts) -> str: ...


class RoutedResponder:
    def __init__(self, gateway: ModelGateway) -> None:
        self._gateway = gateway
        self._safety_net = TemplateResponder()

    def respond(self, facts: Facts) -> str:
        context = RouteContext(
            Task.RESPONSE,
            text=facts.mention or "",
            language=facts.language,
            attributes={"kind": facts.kind.value},
        )
        try:
            return self._gateway.run(
                context, lambda model: self._checked(model.respond(facts), facts)
            ).value
        except NoModelAvailableError:
            return self._safety_net.respond(facts)

    @staticmethod
    def _checked(text: str, facts: Facts) -> str:
        if not isinstance(text, str) or not text.strip():
            raise UngroundedReplyError("empty reply")
        violations = find_violations(text, facts)
        if violations:
            raise UngroundedReplyError("; ".join(violations))
        return text.strip()
