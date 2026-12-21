"""CSV and Excel statement parser.

Banks export CSVs with wildly different headers for the same thing:
``Txn Date`` / ``Value Dt`` / ``Transaction Date``, ``Withdrawal Amt.`` /
``Debit`` / ``Dr Amount``. Rather than one mapping per bank, headers are matched
by normalizing them and scoring against a synonym list, so an unseen bank's
export usually still works.
"""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Any

import pandas as pd
from rapidfuzz import fuzz

from fincat.parsing.base import ParsedStatement, ParseError, StatementParser
from fincat.parsing.normalize import direction_from_columns, normalize, parse_amount

#: Logical field -> header synonyms. Order matters only for readability.
HEADER_SYNONYMS: dict[str, tuple[str, ...]] = {
    "date": (
        "date",
        "txn date",
        "transaction date",
        "tran date",
        "value date",
        "value dt",
        "posting date",
        "book date",
        "date of transaction",
    ),
    "narration": (
        "narration",
        "description",
        "particulars",
        "transaction remarks",
        "remarks",
        "details",
        "transaction details",
        "transaction description",
        "narrative",
    ),
    "reference": (
        "ref no",
        "reference number",
        "cheque no",
        "chq no",
        "chq ref no",
        "cheque reference number",
        "utr",
        "transaction id",
    ),
    "withdrawal": (
        "withdrawal amt",
        "withdrawal amount",
        "debit",
        "debit amount",
        "dr amount",
        "withdrawal",
        "paid out",
        "amount debited",
        "debit amt",
    ),
    "deposit": (
        "deposit amt",
        "deposit amount",
        "credit",
        "credit amount",
        "cr amount",
        "deposit",
        "paid in",
        "amount credited",
        "credit amt",
    ),
    "amount": (
        "amount",
        "transaction amount",
        "txn amount",
        "amount inr",
        "amt",
    ),
    "direction": (
        "type",
        "dr cr",
        "dr / cr",
        "debit credit",
        "transaction type",
        "cr dr",
        "indicator",
    ),
    "balance": (
        "balance",
        "closing balance",
        "available balance",
        "running balance",
        "balance amt",
        "bal",
    ),
}

#: Below this rapidfuzz score a header is treated as unrecognised.
_MATCH_THRESHOLD = 86

_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")


def normalize_header(header: object) -> str:
    """Lower-case, strip punctuation and currency noise from a column name."""
    text = str(header or "").lower().replace("_", " ")
    text = _NON_ALNUM.sub(" ", text)
    text = re.sub(r"\b(inr|rs|rupees|in rs|\(inr\))\b", " ", text)
    return " ".join(text.split())


def match_headers(headers: list[object]) -> dict[str, str]:
    """Map logical field -> actual column name.

    Each logical field takes the best-scoring unclaimed column, so ``Debit`` and
    ``Credit`` cannot both be assigned to ``withdrawal``.
    """
    normalized = {str(h): normalize_header(h) for h in headers}
    claimed: set[str] = set()
    mapping: dict[str, str] = {}

    # Score every (field, column) pair, then assign greedily by best score.
    scored: list[tuple[float, str, str]] = []
    for field_name, synonyms in HEADER_SYNONYMS.items():
        for original, norm in normalized.items():
            if not norm:
                continue
            best = max(
                (
                    fuzz.ratio(norm, syn)
                    if norm != syn
                    else 100.0
                    for syn in synonyms
                ),
                default=0.0,
            )
            # An exact substring match is strong evidence even if the string is
            # longer, e.g. "withdrawal amt (inr)" -> "withdrawal amt".
            for syn in synonyms:
                if syn and syn in norm:
                    best = max(best, 95.0 if norm != syn else 100.0)
            if best >= _MATCH_THRESHOLD:
                scored.append((best, field_name, original))

    for _score, field_name, original in sorted(scored, key=lambda t: -t[0]):
        if field_name in mapping or original in claimed:
            continue
        mapping[field_name] = original
        claimed.add(original)

    return mapping


def _sniff_delimiter(sample: str) -> str:
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _find_header_row(rows: list[list[str]], max_scan: int = 25) -> int:
    """Locate the real header row.

    Indian statements put the account holder's name, address, account number and
    a statement period above the table, so row 0 is rarely the header. The header
    is the first row that maps to at least a date column and one money column.
    """
    best_row, best_score = 0, -1
    for index, row in enumerate(rows[:max_scan]):
        mapping = match_headers(list(row))
        has_date = "date" in mapping
        has_money = bool({"withdrawal", "deposit", "amount"} & mapping.keys())
        score = len(mapping) + (5 if has_date else 0) + (5 if has_money else 0)
        if has_date and has_money and score > best_score:
            best_row, best_score = index, score
    return best_row


#: Leading bytes of a modern spreadsheet (.xlsx/.xlsm are zip archives) and of
#: the obsolete OLE2 .xls format, which no declared dependency can read.
_XLSX_MAGIC = b"PK\x03\x04"
_XLS_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


def _looks_like_xlsx(data: bytes) -> bool:
    """True if ``data`` begins like a zip archive, as .xlsx and .xlsm do."""
    return data[:4] == _XLSX_MAGIC


class CsvStatementParser(StatementParser):
    """Parses ``.csv``, ``.tsv``, ``.txt``, ``.xlsx`` and ``.xlsm`` statements."""

    bank_name = "CSV"
    priority = 10

    SUFFIXES = {".csv", ".txt", ".tsv", ".xlsx", ".xlsm"}

    def can_parse(self, first_page_text: str) -> bool:
        # Dispatch for CSV is by file extension, handled in loader.py.
        return False

    # -- reading -----------------------------------------------------------

    def _read_excel(self, data: bytes) -> pd.DataFrame:
        """Read a spreadsheet, finding the header row the same way CSV does."""
        try:
            raw = pd.read_excel(io.BytesIO(data), header=None, dtype=str)
        except ImportError as exc:  # openpyxl is declared, but may be absent
            raise ParseError(
                "Reading spreadsheets needs the 'openpyxl' package, which is "
                "not installed. Install it with `pip install openpyxl`, or save "
                "the statement as CSV and upload that."
            ) from exc
        if raw.empty:
            raise ParseError("The spreadsheet is empty.")
        rows = raw.fillna("").astype(str).values.tolist()
        header_row = _find_header_row(rows)
        return pd.read_excel(io.BytesIO(data), header=header_row, dtype=str)

    def _read_table(self, source: Any) -> pd.DataFrame:
        path = Path(source) if isinstance(source, (str, Path)) else None

        # Read the bytes first, so Excel is recognised by content rather than by
        # extension. An upload arrives as a stream with no path, so dispatching
        # on the suffix alone would send a spreadsheet down the CSV branch and
        # decode zip bytes as text.
        raw_bytes: bytes | None = None
        if path is not None:
            raw_bytes = path.read_bytes()
        elif isinstance(source, bytes):
            raw_bytes = source
        elif hasattr(source, "read"):
            data = source.read()
            raw_bytes = data if isinstance(data, bytes) else str(data).encode("utf-8")

        if raw_bytes is not None and _looks_like_xlsx(raw_bytes):
            return self._read_excel(raw_bytes)
        if raw_bytes is not None and raw_bytes[:8] == _XLS_MAGIC:
            raise ParseError(
                "This is an old-format .xls file, which cannot be read. Open it "
                "in a spreadsheet program and save it as .xlsx or .csv, then "
                "upload that."
            )

        if raw_bytes is not None:
            text = raw_bytes.decode("utf-8-sig", errors="replace")
        else:
            text = str(source)

        if not text.strip():
            raise ParseError("The file is empty.")

        delimiter = _sniff_delimiter(text[:4096])
        rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
        rows = [r for r in rows if any(str(cell).strip() for cell in r)]
        if not rows:
            raise ParseError("The file has no non-empty rows.")

        header_row = _find_header_row(rows)
        return pd.read_csv(
            io.StringIO(text),
            delimiter=delimiter,
            skiprows=header_row,
            dtype=str,
            keep_default_na=False,
            on_bad_lines="skip",
            engine="python",
        )

    # -- parsing -----------------------------------------------------------

    def parse(self, source: Any) -> pd.DataFrame:
        table = self._read_table(source)
        table = table.loc[:, [c for c in table.columns if not str(c).startswith("Unnamed")]]
        mapping = match_headers(list(table.columns))

        if "date" not in mapping:
            raise ParseError(
                "No date column found. Columns read: "
                + ", ".join(str(c) for c in table.columns)
            )
        if not ({"withdrawal", "deposit", "amount"} & mapping.keys()):
            raise ParseError(
                "No amount column found. Columns read: "
                + ", ".join(str(c) for c in table.columns)
            )

        out = pd.DataFrame(index=table.index)
        out["date"] = table[mapping["date"]]

        narration_parts: list[pd.Series] = []
        if "narration" in mapping:
            narration_parts.append(table[mapping["narration"]].astype(str))
        if "reference" in mapping:
            narration_parts.append(table[mapping["reference"]].astype(str))
        if narration_parts:
            out["narration"] = (
                pd.concat(narration_parts, axis=1)
                .apply(lambda r: " ".join(p.strip() for p in r if p and p.strip().lower() != "nan"), axis=1)
            )
        else:
            out["narration"] = ""

        if {"withdrawal", "deposit"} & mapping.keys():
            withdrawals = (
                table[mapping["withdrawal"]] if "withdrawal" in mapping else pd.Series("", index=table.index)
            )
            deposits = (
                table[mapping["deposit"]] if "deposit" in mapping else pd.Series("", index=table.index)
            )
            pairs = [
                direction_from_columns(w, d)
                for w, d in zip(withdrawals, deposits, strict=True)
            ]
            out["amount"] = [p[0] for p in pairs]
            out["direction"] = [p[1] for p in pairs]
        else:
            amounts = [parse_amount(v) for v in table[mapping["amount"]]]
            out["amount"] = [a.value for a in amounts]
            if "direction" in mapping:
                out["direction"] = table[mapping["direction"]]
            else:
                out["direction"] = [a.direction for a in amounts]

        out["balance"] = table[mapping["balance"]] if "balance" in mapping else pd.NA
        out["bank"] = self.bank_name
        out["account_mask"] = ""

        # Export footers ("Total", "Closing balance") have no usable date and are
        # dropped by normalize(); nothing extra to do here.
        return out


def parse_csv(source: Any, *, bank: str | None = None) -> ParsedStatement:
    """Parse a CSV/Excel statement into a :class:`ParsedStatement`."""
    parser = CsvStatementParser()
    raw = parser.parse(source)
    transactions, warnings = normalize(raw, bank=bank or parser.bank_name)
    source_name = str(source) if isinstance(source, (str, Path)) else "<uploaded file>"
    return ParsedStatement(
        transactions=transactions,
        bank=bank or parser.bank_name,
        parser_name=parser.name,
        source_file=source_name,
        warnings=warnings,
        meta={"columns_matched": sorted(match_headers(list(raw.columns)).keys())},
    )


__all__ = [
    "HEADER_SYNONYMS",
    "CsvStatementParser",
    "match_headers",
    "normalize_header",
    "parse_csv",
]
