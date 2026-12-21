"""Shared PDF table extraction.

The hard parts of reading a bank PDF are the same for every bank:

* page headers and footers repeat on every page and must not become rows
* a narration that wraps onto a second line arrives as a row with no date and
  no amount, and has to be stitched onto the row above
* some statements draw ruling lines (``lattice``) and some rely on whitespace
  alignment (``stream``), so one extraction strategy is never enough

This module handles all of that and hands each bank parser a clean list of rows.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from fincat.parsing.base import ParseError, PasswordRequiredError, StatementParser
from fincat.parsing.normalize import parse_amount, parse_date

#: pdfplumber settings tried in order; the first that yields rows wins.
TABLE_STRATEGIES: tuple[dict[str, Any], ...] = (
    # Ruled tables: most HDFC/ICICI e-statements.
    {
        "vertical_strategy": "lines",
        "horizontal_strategy": "lines",
        "snap_tolerance": 4,
        "join_tolerance": 4,
    },
    # Ruled columns, whitespace rows: common when row separators are missing.
    {
        "vertical_strategy": "lines",
        "horizontal_strategy": "text",
        "snap_tolerance": 4,
        "text_y_tolerance": 2,
    },
    # Fully whitespace-aligned: SBI and most "plain" exports.
    {
        "vertical_strategy": "text",
        "horizontal_strategy": "text",
        "text_x_tolerance": 2,
        "text_y_tolerance": 2,
    },
)

#: Lines that are page furniture rather than transactions.
_NOISE_PATTERNS = (
    r"^\s*page\s+\d+\s*(of\s+\d+)?\s*$",
    r"statement\s+of\s+account",
    r"account\s+statement",
    r"this\s+is\s+a\s+computer\s+generated",
    r"registered\s+office",
    r"customer\s+care",
    r"opening\s+balance",
    r"closing\s+balance",
    r"^\s*b/?f\s*$",
    r"^\s*c/?f\s*$",
    r"carried\s+forward",
    r"brought\s+forward",
    r"total\s+debit",
    r"total\s+credit",
    r"statement\s+summary",
    r"nomination\s+registered",
    r"ifsc\s*[:\-]",
    r"micr\s*[:\-]",
    r"^\s*date\s+narration",
    r"^\s*txn\s+date",
    r"^\s*particulars\s*$",
)

_NOISE_RE = re.compile("|".join(_NOISE_PATTERNS), re.IGNORECASE)

_DATE_TOKEN_RE = re.compile(
    r"^\s*(\d{1,2}[-/.](?:\d{1,2}|[A-Za-z]{3,9})[-/.]\d{2,4}|\d{4}-\d{2}-\d{2})\s*$"
)


def is_noise(text: str) -> bool:
    """Whether a line is page furniture rather than a transaction."""
    if not text or not text.strip():
        return True
    return bool(_NOISE_RE.search(text))


def looks_like_date(cell: object) -> bool:
    """Cheap test used to decide whether a row starts a new transaction."""
    if cell is None:
        return False
    text = str(cell).strip()
    if not text:
        return False
    if _DATE_TOKEN_RE.match(text):
        return True
    return parse_date(text) is not None


def has_amount(cells: list[object]) -> bool:
    """Whether any cell in the row parses as a money value."""
    return any(parse_amount(cell).value is not None for cell in cells)


#: Words that only appear in a column header, never in a narration cell.
_HEADER_WORDS = frozenset(
    {
        "date",
        "txn",
        "tran",
        "value",
        "transaction",
        "narration",
        "particulars",
        "description",
        "remarks",
        "details",
        "chq",
        "cheque",
        "ref",
        "no",
        "sno",
        "s",
        "withdrawal",
        "deposit",
        "debit",
        "credit",
        "balance",
        "amt",
        "amount",
        "dr",
        "cr",
        "type",
        "closing",
        "running",
        "serial",
        "inr",
    }
)


def is_header_row(cells: list[str]) -> bool:
    """Whether a row is a repeated column header rather than a transaction.

    ``repeatRows`` reprints the header on every page, and a bank with an extra
    leading column (ICICI's serial number) does not match the anchored noise
    patterns. Checking the vocabulary instead catches the header on any layout:
    a header row carries no date and no amount, and every word in it comes from
    the fixed set of column names.
    """
    filled = [c.strip() for c in cells if c and c.strip()]
    if len(filled) < 3:
        return False
    if any(looks_like_date(c) for c in filled):
        return False
    if has_amount(filled):
        return False
    words = [
        word.strip(".:()/")
        for cell in filled
        for word in cell.lower().replace("/", " ").replace(".", " ").split()
    ]
    words = [w for w in words if w]
    if not words:
        return False
    return all(word in _HEADER_WORDS for word in words)


@dataclass
class ExtractedTable:
    """Rows pulled from one PDF, with the strategy that produced them."""

    rows: list[list[str]]
    strategy_index: int
    pages: int

    @property
    def strategy(self) -> dict[str, Any]:
        return TABLE_STRATEGIES[self.strategy_index]


def open_pdf(source: Any, password: str | None = None):
    """Open a PDF, raising a clear error when it needs a password.

    The password is used to open the file and then forgotten - it is never
    written to disk or kept on the parser.
    """
    try:
        import pdfplumber
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise ParseError("pdfplumber is required to read PDF statements.") from exc

    try:
        return pdfplumber.open(source, password=password or "")
    except Exception as exc:
        if _is_password_error(exc):
            raise PasswordRequiredError(
                "This statement is password protected. "
                "Indian e-statements usually use a combination of your name, "
                "date of birth or customer ID."
            ) from exc
        raise ParseError(f"Could not open the PDF: {exc}") from exc


def _is_password_error(exc: BaseException, *, depth: int = 6) -> bool:
    """Whether this exception means the PDF needs a password.

    pdfplumber wraps whatever pdfminer raised in a ``PdfminerException``, and
    what survives into the wrapper differs by version. On one version
    ``str(exc)`` is ``"PDFPasswordIncorrect"``; on an older one it is the empty
    string, and matching the message alone silently turned "this file needs a
    password" into "this file is corrupt" - a message that sends the user off
    to re-download a statement that was never broken.

    The exception *type* names carry the signal on every version tried, so the
    whole cause chain is inspected rather than only the top-level message.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and depth > 0 and id(current) not in seen:
        seen.add(id(current))
        haystack = f"{type(current).__name__} {current}".lower()
        if "password" in haystack or "encrypt" in haystack:
            return True
        current = current.__cause__ or current.__context__
        depth -= 1
    return False


def extract_rows(pdf: Any, *, max_strategies: int = len(TABLE_STRATEGIES)) -> ExtractedTable:
    """Extract candidate transaction rows from every page.

    Tries each table strategy until one produces a plausible number of rows that
    look like transactions, then returns those rows with noise removed.
    """
    best: ExtractedTable | None = None

    for index, settings in enumerate(TABLE_STRATEGIES[:max_strategies]):
        rows: list[list[str]] = []
        for page in pdf.pages:
            try:
                tables = page.extract_tables(table_settings=settings) or []
            except Exception:
                continue
            for table in tables:
                for row in table:
                    cells = [("" if c is None else str(c).replace("\n", " ").strip()) for c in row]
                    if not any(cells):
                        continue
                    joined = " ".join(cells)
                    if is_noise(joined) or is_header_row(cells):
                        continue
                    rows.append(cells)

        if not rows:
            continue

        candidate = ExtractedTable(rows=rows, strategy_index=index, pages=len(pdf.pages))
        n_txn_like = sum(1 for r in candidate.rows if looks_like_date(r[0]) and has_amount(r))
        if best is None or n_txn_like > sum(
            1 for r in best.rows if looks_like_date(r[0]) and has_amount(r)
        ):
            best = candidate
        if n_txn_like >= 5:
            return candidate

    if best is None:
        raise ParseError(
            "No tables could be extracted from this PDF. "
            "If it is a scanned image, OCR is needed first."
        )
    return best


def merge_wrapped_rows(
    rows: list[list[str]],
    *,
    date_column: int = 0,
    narration_column: int = 1,
) -> list[list[str]]:
    """Stitch wrapped narration lines back onto the transaction above.

    A continuation row has no date and no amount; everything it carries is extra
    narration text. Rows before the first real transaction are dropped.
    """
    merged: list[list[str]] = []

    for row in rows:
        date_cell = row[date_column] if len(row) > date_column else ""
        starts_transaction = looks_like_date(date_cell) and has_amount(row)

        if starts_transaction or not merged:
            if starts_transaction:
                merged.append(list(row))
            # Rows before the first transaction are header junk; skip them.
            continue

        # Continuation: append any text to the narration of the previous row.
        extra = " ".join(
            cell for i, cell in enumerate(row) if cell and i != date_column
        ).strip()
        if not extra:
            continue
        target = merged[-1]
        while len(target) <= narration_column:
            target.append("")
        target[narration_column] = f"{target[narration_column]} {extra}".strip()

    return merged


class PdfStatementParser(StatementParser):
    """Base class for PDF parsers, with the extraction plumbing built in."""

    #: Index of the date column in the extracted rows.
    date_column: int = 0
    #: Index of the narration column.
    narration_column: int = 1

    def rows_from_pdf(self, pdf: Any) -> list[list[str]]:
        table = extract_rows(pdf)
        return merge_wrapped_rows(
            table.rows,
            date_column=self.date_column,
            narration_column=self.narration_column,
        )


__all__ = [
    "TABLE_STRATEGIES",
    "ExtractedTable",
    "PdfStatementParser",
    "extract_rows",
    "has_amount",
    "is_header_row",
    "is_noise",
    "looks_like_date",
    "merge_wrapped_rows",
    "open_pdf",
]
