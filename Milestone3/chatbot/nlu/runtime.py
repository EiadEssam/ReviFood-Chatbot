"""Session-safe E4c adapter for the shared application engine."""
from .semantic_repair_e4c import SemanticRepair


class RuntimeSemanticRepair:
    """A fresh repair worker per parse; no shared event history or outage flag.

    The tested E4c implementation and its fallback remain unchanged. A later
    request may retry Ollama after an outage instead of disabling it forever.
    """

    def __init__(self, catalog):
        self.catalog = catalog

    def repair(self, message, state, memory, raw, cues):
        return SemanticRepair(self.catalog).repair(message, state, memory, raw, cues)
