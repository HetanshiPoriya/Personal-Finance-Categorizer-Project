"""Parser interface and the result object.

Every bank gets one :class:`StatementParser` subclass. A parser only has to
turn its bank's layout into the raw column contract from :mod:`fincat.schema`;
date parsing, amount cleaning, deduplication and the balance check all happen
afterwards in :mod:`fincat.parsing.normalize`.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


class ParseError(Exception):
    """Raised when a statement cannot be read at all."""


class UnsupportedStatementError(ParseError):
    """Raised when no parser recognises the file."""


class PasswordRequiredError(ParseError):
    """Raised when a PDF is encrypted and no (or a wrong) password was given."""


@dataclass
class ParsedStatement:
    """A parsed statement plus everything the UI needs to report on it."""

    transactions: pd.DataFrame
    bank: str
    parser_name: str
    source_file: str = ""
    account_mask: str = ""
    #: Non-fatal problems: dropped rows, failed balance checks, odd layouts.
    warnings: list[str] = field(default_factory=list)
    #: Free-form details for the parsing summary panel.
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_transactions(self) -> int:
        return len(self.transactions)

    @property
    def date_range(self) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
        if self.transactions.empty or "date" not in self.transactions:
            return (None, None)
        dates = pd.to_datetime(self.transactions["date"], errors="coerce").dropna()
        if dates.empty:
            return (None, None)
        return (dates.min(), dates.max())

    def summary(self) -> str:
        """One line for the upload page: what was read and whether to trust it."""
        start, end = self.date_range
        span = (
            f"{start:%d %b %Y} to {end:%d %b %Y}"
            if start is not None and end is not None
            else "no dated rows"
        )
        status = "balance check passed" if not self.warnings else f"{len(self.warnings)} warning(s)"
        return f"{self.n_transactions} transactions, {span}, {self.bank} - {status}"


class StatementParser(ABC):
    """Base class for all statement parsers."""

    #: Human-readable bank name written into the ``bank`` column.
    bank_name: str = "UNKNOWN"

    #: Strings that identify this bank on the first page, matched case-insensitively.
    identifiers: tuple[str, ...] = ()

    #: Tried in ascending order; the generic fallback uses a high number.
    priority: int = 100

    @property
    def name(self) -> str:
        return type(self).__name__

    def can_parse(self, first_page_text: str) -> bool:
        """Whether this parser recognises the statement.

        The default checks :attr:`identifiers` against the first page. Banks whose
        statements need stronger evidence (an IFSC prefix, a column header) should
        override this.
        """
        if not first_page_text:
            return False
        haystack = _squash(first_page_text)
        return any(_squash(token) in haystack for token in self.identifiers)

    @abstractmethod
    def parse(self, source: Any) -> pd.DataFrame:
        """Return raw rows for this statement.

        Must produce the columns in ``schema.RAW_COLUMNS``. Values may still be
        strings at this point - ``normalize()`` cleans them.
        """

    def extract_account_mask(self, first_page_text: str) -> str:
        """Best-effort masked account number, e.g. ``XXXX1234``.

        Account numbers are never stored in full: only the last four digits are
        kept, which is enough to tell two accounts apart in the UI.
        """
        if not first_page_text:
            return ""
        patterns = (
            r"(?:A/?C|ACCOUNT)\s*(?:NO\.?|NUMBER|#)?\s*[:\-]?\s*([X\*\d][X\*\d\s\-]{6,})",
            r"\b([X\*]{4,}\d{4})\b",
        )
        for pattern in patterns:
            match = re.search(pattern, first_page_text, re.IGNORECASE)
            if match:
                digits = re.sub(r"\D", "", match.group(1))
                if len(digits) >= 4:
                    return f"XXXX{digits[-4:]}"
        return ""

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{self.name} bank={self.bank_name}>"


def _squash(text: str) -> str:
    """Upper-case and collapse whitespace, so layout quirks do not break matching."""
    return " ".join(str(text).upper().split())


__all__ = [
    "ParseError",
    "ParsedStatement",
    "PasswordRequiredError",
    "StatementParser",
    "UnsupportedStatementError",
]
