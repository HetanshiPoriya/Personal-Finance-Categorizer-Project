"""Per-bank PDF parsers.

Each bank differs only in its column layout, so the shared work lives in
:mod:`fincat.parsing.pdf_base` and a bank parser is mostly a column map plus the
strings that identify it on page 1.

Starting set: HDFC, SBI, ICICI, Axis, Kotak, and a generic fallback that infers
the layout from the row shape when the bank is not recognised.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from fincat.parsing.base import ParseError
from fincat.parsing.normalize import direction_from_columns, parse_amount
from fincat.parsing.pdf_base import PdfStatementParser, has_amount, looks_like_date


class ColumnMapParser(PdfStatementParser):
    """A PDF parser defined by fixed column positions.

    ``columns`` maps a logical field to the index of the column that holds it in
    the extracted rows. ``withdrawal``/``deposit`` are used when the bank prints
    two money columns, ``amount``/``direction`` when it prints one.
    """

    columns: dict[str, int] = {}

    def parse(self, source: Any) -> pd.DataFrame:
        rows = self.rows_from_pdf(source)
        if not rows:
            raise ParseError(f"{self.bank_name}: no transaction rows found.")
        return self.rows_to_frame(rows)

    def _cell(self, row: list[str], field: str) -> str:
        index = self.columns.get(field)
        if index is None or index >= len(row):
            return ""
        return row[index]

    def rows_to_frame(self, rows: list[list[str]]) -> pd.DataFrame:
        records: list[dict[str, Any]] = []
        for row in rows:
            withdrawal = self._cell(row, "withdrawal")
            deposit = self._cell(row, "deposit")

            if "withdrawal" in self.columns or "deposit" in self.columns:
                amount, direction = direction_from_columns(withdrawal, deposit)
            else:
                parsed = parse_amount(self._cell(row, "amount"))
                amount = parsed.value
                direction = self._cell(row, "direction") or parsed.direction

            narration = " ".join(
                part
                for part in (
                    self._cell(row, "narration"),
                    self._cell(row, "reference"),
                )
                if part
            ).strip()

            records.append(
                {
                    "date": self._cell(row, "date"),
                    "narration": narration,
                    "amount": amount,
                    "direction": direction,
                    "balance": self._cell(row, "balance"),
                    "bank": self.bank_name,
                    "account_mask": "",
                }
            )

        return pd.DataFrame.from_records(records)


class HdfcParser(ColumnMapParser):
    """HDFC Bank savings statement.

    Layout: Date | Narration | Chq/Ref No | Value Dt | Withdrawal | Deposit | Balance
    """

    bank_name = "HDFC"
    identifiers = ("HDFC BANK", "HDFC0", "hdfcbank.com")
    priority = 20
    columns = {
        "date": 0,
        "narration": 1,
        "reference": 2,
        "withdrawal": 4,
        "deposit": 5,
        "balance": 6,
    }


class SbiParser(ColumnMapParser):
    """State Bank of India statement.

    Layout: Txn Date | Value Date | Description | Ref No | Debit | Credit | Balance
    """

    bank_name = "SBI"
    identifiers = ("STATE BANK OF INDIA", "SBIN0", "onlinesbi")
    priority = 20
    columns = {
        "date": 0,
        "narration": 2,
        "reference": 3,
        "withdrawal": 4,
        "deposit": 5,
        "balance": 6,
    }


class IciciParser(ColumnMapParser):
    """ICICI Bank statement.

    Layout: S No | Value Date | Txn Date | Cheque No | Description | Debit | Credit | Balance
    """

    bank_name = "ICICI"
    identifiers = ("ICICI BANK", "ICIC0", "icicibank.com")
    priority = 20
    columns = {
        "date": 2,
        "narration": 4,
        "reference": 3,
        "withdrawal": 5,
        "deposit": 6,
        "balance": 7,
    }

    # ICICI prints a serial number first, so the date is not in column 0 and the
    # narration is not in column 1. merge_wrapped_rows needs both positions to
    # spot continuation lines and append wrapped text to the right cell.
    date_column = 2
    narration_column = 4


class AxisParser(ColumnMapParser):
    """Axis Bank statement.

    Layout: Tran Date | Chq No | Particulars | Debit | Credit | Balance
    """

    bank_name = "AXIS"
    identifiers = ("AXIS BANK", "UTIB0", "axisbank.com")
    priority = 20
    columns = {
        "date": 0,
        "reference": 1,
        "narration": 2,
        "withdrawal": 3,
        "deposit": 4,
        "balance": 5,
    }
    narration_column = 2


class KotakParser(ColumnMapParser):
    """Kotak Mahindra Bank statement.

    Layout: Date | Narration | Chq/Ref No | Withdrawal(Dr)/Deposit(Cr) | Balance
    Kotak prints one signed amount column with a Dr/Cr suffix.
    """

    bank_name = "KOTAK"
    identifiers = ("KOTAK MAHINDRA", "KKBK0", "kotak.com")
    priority = 20
    columns = {
        "date": 0,
        "narration": 1,
        "reference": 2,
        "amount": 3,
        "balance": 4,
    }


class GenericPdfParser(PdfStatementParser):
    """Fallback for unrecognised banks.

    Infers the layout from the data instead of a fixed map: the first cell that
    parses as a date is the date, the longest text cell is the narration, and the
    money cells are read right-to-left - the last is the running balance and the
    one before it is the transaction amount, which is how nearly every Indian
    statement is laid out.
    """

    bank_name = "UNKNOWN"
    priority = 999

    def can_parse(self, first_page_text: str) -> bool:
        return True  # last resort

    def parse(self, source: Any) -> pd.DataFrame:
        rows = self.rows_from_pdf(source)
        if not rows:
            raise ParseError("No transaction rows could be identified in this PDF.")

        records: list[dict[str, Any]] = []
        for row in rows:
            date_cell = next((c for c in row if looks_like_date(c)), "")
            if not date_cell:
                continue

            money: list[tuple[int, float]] = []
            for index, cell in enumerate(row):
                if cell is date_cell:
                    continue
                value = parse_amount(cell).value
                if value is not None and cell.strip() and any(ch.isdigit() for ch in cell):
                    money.append((index, value))

            if not money:
                continue

            balance = money[-1][1] if len(money) >= 2 else None
            amount = money[-2][1] if len(money) >= 2 else money[-1][1]
            money_indexes = {i for i, _ in money}

            narration = max(
                (
                    cell
                    for index, cell in enumerate(row)
                    if index not in money_indexes and cell is not date_cell
                ),
                key=len,
                default="",
            )

            records.append(
                {
                    "date": date_cell,
                    "narration": narration,
                    "amount": amount,
                    # Direction is unknowable from position alone; the balance
                    # walk in normalize() reports it if this guess is wrong, and
                    # narration keywords usually settle it.
                    "direction": None,
                    "balance": balance,
                    "bank": self.bank_name,
                    "account_mask": "",
                }
            )

        if not records:
            raise ParseError("Rows were extracted but none looked like transactions.")
        return pd.DataFrame.from_records(records)


#: Tried in priority order by the loader.
PDF_PARSERS: tuple[PdfStatementParser, ...] = (
    HdfcParser(),
    SbiParser(),
    IciciParser(),
    AxisParser(),
    KotakParser(),
    GenericPdfParser(),
)


#: How many lines at the top of page 1 count as the statement header.
HEADER_LINES = 12


#: A line that opens with a date - optionally behind a serial number, as ICICI
#: prints - is a transaction, not part of the masthead.
_TXN_LINE_RE = re.compile(
    r"^\s*(?:\d{1,4}\s+)?"
    r"\d{1,2}\s*[/\-.]\s*(?:\d{1,2}|[A-Za-z]{3,9})\s*[/\-.]\s*\d{2,4}\b"
)


def header_text(first_page_text: str, *, max_lines: int = HEADER_LINES) -> str:
    """The masthead of a statement: bank name, address, account details.

    Detection must not read the transaction rows. Narrations routinely name
    other banks - an Axis statement is full of ``SBIN0001234`` references and
    ``@hdfcbank`` handles - so matching against the whole page makes nearly
    every statement look like whichever bank is mentioned first, and the wrong
    column map is then applied to it.

    The masthead ends at the first line that opens with a date, or after
    ``max_lines``, whichever comes first.
    """
    if not first_page_text:
        return ""
    header: list[str] = []
    for line in first_page_text.splitlines():
        if not line.strip():
            continue
        if _TXN_LINE_RE.match(line):
            break
        header.append(line)
        if len(header) >= max_lines:
            break
    return "\n".join(header)


def detect_parser(first_page_text: str) -> PdfStatementParser:
    """Choose a parser from the header of page 1."""
    header = header_text(first_page_text)
    for parser in sorted(PDF_PARSERS, key=lambda p: p.priority):
        if parser.can_parse(header):
            return parser
    return GenericPdfParser()


__all__ = [
    "PDF_PARSERS",
    "AxisParser",
    "ColumnMapParser",
    "GenericPdfParser",
    "HdfcParser",
    "IciciParser",
    "KotakParser",
    "SbiParser",
    "HEADER_LINES",
    "detect_parser",
    "has_amount",
    "header_text",
]
