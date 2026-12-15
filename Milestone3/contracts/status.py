"""Status and error contracts shared by all Milestone 3 modules."""

from __future__ import annotations

import dataclasses
from enum import Enum
from typing import Generic, Mapping, Optional, TypeVar


class ResponseStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    INVALID_INPUT = "invalid_input"
    UNSUPPORTED = "unsupported"
    NOT_FOUND = "not_found"
    INTERNAL_ERROR = "internal_error"
    NOT_IMPLEMENTED = "not_implemented"


class ErrorCode(str, Enum):
    INVALID_INPUT = "invalid_input"
    EMPTY_TEXT = "empty_text"
    UNSUPPORTED_LOCATION = "unsupported_location"
    UNSUPPORTED_CUISINE = "unsupported_cuisine"
    PLACE_NOT_FOUND = "place_not_found"
    REVIEW_NOT_FOUND = "review_not_found"
    NOT_IMPLEMENTED = "not_implemented"
    INTERNAL_ERROR = "internal_error"


JsonScalar = str | int | float | bool | None


@dataclasses.dataclass(frozen=True)
class ErrorDetail:
    code: ErrorCode
    message: str
    field: Optional[str] = None
    details: Mapping[str, JsonScalar] = dataclasses.field(
        default_factory=dict
    )


T = TypeVar("T")


@dataclasses.dataclass(frozen=True)
class ServiceResponse(Generic[T]):
    status: ResponseStatus
    data: Optional[T] = None
    error: Optional[ErrorDetail] = None
