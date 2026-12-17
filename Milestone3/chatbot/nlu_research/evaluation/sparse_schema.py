"""Sparse transport schema; canonical evaluation remains unchanged."""
from .schema import SCHEMA, FIELDS, validate
from copy import deepcopy
SPARSE_SCHEMA = deepcopy(SCHEMA)
SPARSE_SCHEMA['required'] = ['intent']
DEFAULTS = {k: ([] if spec.get('type') == 'array' else None) for k,spec in FIELDS.items() if k != 'intent'}
def expand_sparse(obj):
    if not isinstance(obj, dict) or 'intent' not in obj or set(obj) - set(FIELDS):
        raise ValueError('invalid sparse keys')
    return validate({**deepcopy(DEFAULTS), **obj})
