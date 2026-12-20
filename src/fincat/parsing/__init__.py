"""Statement ingestion: PDF and CSV parsers plus normalization."""

from __future__ import annotations

from fincat.parsing.banks import (
    PDF_PARSERS,
    AxisParser,
    GenericPdfParser,
    HdfcParser,
    IciciParser,
    KotakParser,
    SbiParser,
    detect_parser,
)
from fincat.parsing.base import (
    ParsedStatement,
    ParseError,
    PasswordRequiredError,
    StatementParser,
    UnsupportedStatementError,
)
from fincat.parsing.csv_parser import CsvStatementParser, match_headers, parse_csv
from fincat.parsing.loader import load_many, load_pdf, load_statement
from fincat.parsing.normalize import (
    BalanceCheck,
    check_running_balance,
    deduplicate,
    direction_from_columns,
    normalize,
    parse_amount,
    parse_date,
    parse_direction,
)

__all__ = [
    "PDF_PARSERS",
    "AxisParser",
    "BalanceCheck",
    "CsvStatementParser",
    "GenericPdfParser",
    "HdfcParser",
    "IciciParser",
    "KotakParser",
    "ParseError",
    "ParsedStatement",
    "PasswordRequiredError",
    "SbiParser",
    "StatementParser",
    "UnsupportedStatementError",
    "check_running_balance",
    "deduplicate",
    "detect_parser",
    "direction_from_columns",
    "load_many",
    "load_pdf",
    "load_statement",
    "match_headers",
    "normalize",
    "parse_amount",
    "parse_csv",
    "parse_date",
    "parse_direction",
]
