"""Typed exceptions used by the shared contract tests and mock services."""

from __future__ import annotations

from typing import Mapping, Optional

from .status import ErrorCode, ErrorDetail, JsonScalar


class ContractError(Exception):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        field: Optional[str] = None,
        details: Optional[Mapping[str, JsonScalar]] = None,
    ) -> None:
        super().__init__(message)
        self.detail = ErrorDetail(
            code=code,
            message=message,
            field=field,
            details={} if details is None else details,
        )

    def to_detail(self) -> ErrorDetail:
        return self.detail


class InvalidInputError(ContractError):
    pass


class UnsupportedIdentifierError(ContractError):
    pass


class NotFoundError(ContractError):
    pass
