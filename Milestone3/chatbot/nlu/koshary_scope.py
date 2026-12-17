"""Conservative, name-based dish filtering; no menu or cuisine claims."""
from .text import tokenize

_ALIASES = frozenset(("كشري", "koshary", "koshari", "kushari", "koshry"))
_NEG = frozenset(("مش", "بلاش", "بدون", "غير", "not", "no", "without", "except", "msh", "mesh", "balash"))

def _matches(token):
    return bool(token.forms & _ALIASES)

def name_matches(title):
    return any(_matches(t) for t in tokenize(title))

def requested(message):
    tokens = tokenize(message)
    return any(_matches(t) and not any(p.norm in _NEG for p in tokens[max(0, i-3):i])
               for i, t in enumerate(tokens))
