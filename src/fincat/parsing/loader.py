"""The one function the rest of the app calls to read a statement."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from fincat.parsing.banks import detect_parser
from fincat.parsing.base import ParsedStatement, ParseError
from fincat.parsing.csv_parser import CsvStatementParser, parse_csv
from fincat.parsing.normalize import normalize
from fincat.parsing.pdf_base import open_pdf

PDF_SUFFIXES = {".pdf"}


def load_statement(
    source: Any,
    *,
    password: str | None = None,
    bank: str | None = None,
    filename: str | None = None,
) -> ParsedStatement:
    """Read a statement from a path, bytes or file-like object.

    ``filename`` is needed when ``source`` is bytes or a stream, because the file
    type is decided by extension.
    """
    name = filename or (str(source) if isinstance(source, (str, Path)) else "")
    suffix = Path(name).suffix.lower()

    if suffix in PDF_SUFFIXES:
        return load_pdf(source, password=password, bank=bank, filename=name)
    if suffix in CsvStatementParser.SUFFIXES:
        return parse_csv(source, bank=bank)
    if not suffix:
        raise ParseError(
            "Could not tell the file type. Pass filename= so the extension is known."
        )
    raise ParseError(
        f"Unsupported file type {suffix!r}. Supported: PDF, CSV, TSV, XLS, XLSX."
    )


def load_pdf(
    source: Any,
    *,
    password: str | None = None,
    bank: str | None = None,
    filename: str | None = None,
) -> ParsedStatement:
    """Read a PDF statement, auto-detecting the bank."""
    with open_pdf(source, password=password) as pdf:
        if not pdf.pages:
            raise ParseError("The PDF has no pages.")
        first_page_text = pdf.pages[0].extract_text() or ""
        parser = detect_parser(first_page_text)
        account_mask = parser.extract_account_mask(first_page_text)
        raw = parser.parse(pdf)
        n_pages = len(pdf.pages)

    bank_name = bank or parser.bank_name
    transactions, warnings = normalize(raw, bank=bank_name, account_mask=account_mask)

    if parser.bank_name == "UNKNOWN" and bank is None:
        warnings.insert(
            0,
            "The bank was not recognised, so a generic layout was assumed. "
            "Check a few rows against the statement before trusting the totals.",
        )

    return ParsedStatement(
        transactions=transactions,
        bank=bank_name,
        parser_name=parser.name,
        source_file=filename or (str(source) if isinstance(source, (str, Path)) else ""),
        account_mask=account_mask,
        warnings=warnings,
        meta={"pages": n_pages, "password_protected": bool(password)},
    )


def load_many(
    sources: list[Any],
    *,
    password: str | None = None,
) -> tuple[pd.DataFrame, list[ParsedStatement], list[str]]:
    """Read several statements and merge them into one deduplicated table.

    Returns the merged transactions, the individual results (for the per-file
    summary) and any errors, so one unreadable file does not lose the rest.
    """
    from fincat.parsing.normalize import deduplicate

    results: list[ParsedStatement] = []
    errors: list[str] = []
    frames: list[pd.DataFrame] = []

    for source in sources:
        try:
            result = load_statement(source, password=password)
        except ParseError as exc:
            errors.append(f"{source}: {exc}")
            continue
        results.append(result)
        if not result.transactions.empty:
            frames.append(result.transactions)

    if not frames:
        from fincat.schema import empty_frame

        return empty_frame(), results, errors

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values("date", kind="stable").reset_index(drop=True)
    merged, n_dupes = deduplicate(merged)
    if n_dupes:
        errors.append(
            f"Note: {n_dupes} transaction(s) appeared in more than one file and "
            "were counted once."
        )
    return merged, results, errors


__all__ = ["load_many", "load_pdf", "load_statement"]
