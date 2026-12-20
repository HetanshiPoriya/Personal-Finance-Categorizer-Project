"""Normalization: the single place where messy parser output becomes clean data.

Parsers are allowed to be sloppy - they hand over strings in whatever shape the
bank printed them. Everything here turns that into the typed schema:

* dates in any Indian format -> ``datetime64``
* ``1,23,456.78 Cr`` -> ``123456.78`` + ``direction=CREDIT``
* duplicate rows from overlapping statements -> one row
* a running-balance check that catches rows the table extractor dropped
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime

import pandas as pd
from dateutil import parser as dateutil_parser

from fincat.config import load_settings
from fincat.schema import (
    CREDIT,
    DEBIT,
    RAW_COLUMNS,
    coerce_dtypes,
    ensure_columns,
    make_txn_id,
)

# --------------------------------------------------------------------------- #
# Dates
# --------------------------------------------------------------------------- #

#: Ambiguous numeric formats, which must be tried in the order ``dayfirst`` asks
#: for: ``05/06/2026`` is 5 June with dayfirst and 6 May without it.
_DAYFIRST_FORMATS: tuple[str, ...] = (
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d.%m.%Y",
    "%d/%m/%y",
    "%d-%m-%y",
)
_MONTHFIRST_FORMATS: tuple[str, ...] = (
    "%m/%d/%Y",
    "%m-%d-%Y",
    "%m.%d.%Y",
    "%m/%d/%y",
    "%m-%d-%y",
)

#: Unambiguous formats (a month name or an ISO date), order-independent.
_UNAMBIGUOUS_FORMATS: tuple[str, ...] = (
    "%d-%b-%Y",
    "%d-%b-%y",
    "%d %b %Y",
    "%d %b %y",
    "%d-%B-%Y",
    "%d %B %Y",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%b %d, %Y",
    "%d%b%Y",
)

_DATE_CLEAN_RE = re.compile(r"[^\w/\-.,: ]+")


def parse_date(value: object, *, dayfirst: bool = True) -> pd.Timestamp | None:
    """Parse a date from any format an Indian bank is likely to print.

    ``dayfirst`` matters: ``05/06/2026`` is 5 June in India, not 6 May.
    Returns ``None`` when the value cannot be read as a date.
    """
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.normalize()
    if isinstance(value, datetime):
        return pd.Timestamp(value).normalize()
    if isinstance(value, date):
        return pd.Timestamp(value)
    if isinstance(value, float) and pd.isna(value):
        return None

    text = _DATE_CLEAN_RE.sub(" ", str(value)).strip()
    if not text:
        return None

    # Statements often append a time or a value-date in brackets; keep the first token.
    text = text.split("(")[0].strip()

    ordered = (
        _UNAMBIGUOUS_FORMATS + (_DAYFIRST_FORMATS if dayfirst else _MONTHFIRST_FORMATS)
    )
    for fmt in ordered:
        try:
            return pd.Timestamp(datetime.strptime(text, fmt)).normalize()
        except ValueError:
            continue

    try:
        parsed = dateutil_parser.parse(text, dayfirst=dayfirst, fuzzy=False)
    except (ValueError, OverflowError, TypeError):
        return None
    return pd.Timestamp(parsed).normalize()


# --------------------------------------------------------------------------- #
# Amounts
# --------------------------------------------------------------------------- #

_CR_RE = re.compile(r"\b(CR|CREDIT|C)\b\.?$", re.IGNORECASE)
_DR_RE = re.compile(r"\b(DR|DEBIT|D)\b\.?$", re.IGNORECASE)
_AMOUNT_CLEAN_RE = re.compile(r"[^\d.\-+]")
#: Currency prefixes are stripped whole, so the full stop in "Rs." does not
#: survive cleaning and turn "Rs. 1,234.56" into the unparseable ".1234.56".
_CURRENCY_RE = re.compile(r"(?:\bRS\b\.?|\bINR\b\.?|\bRUPEES\b|₹|\$)", re.IGNORECASE)
#: A date must never be read as a money value. Without this, stripping the
#: separators turns "01/12/2026" into 1122026, so the date cell of every row
#: looks like an amount and column inference picks the wrong one.
_DATE_LIKE_RE = re.compile(
    r"^\s*\d{1,4}\s*[/\-.]\s*(?:\d{1,2}|[A-Za-z]{3,9})\s*[/\-.]\s*\d{2,4}\s*$"
)


@dataclass(frozen=True)
class ParsedAmount:
    """An amount plus whatever the text said about its direction."""

    value: float | None
    #: ``CREDIT``/``DEBIT`` if the text carried a Cr/Dr marker or a sign, else None.
    direction: str | None = None

    def __bool__(self) -> bool:
        return self.value is not None

    @property
    def signed_value(self) -> float | None:
        """The value with its sign restored.

        Transaction amounts are stored positive with a separate direction, but a
        *balance* is a signed quantity: an overdrawn account prints ``-220.41``
        or ``220.41 Dr`` and must stay negative, or the running-balance check
        reads the account as climbing while it is in fact falling.
        """
        if self.value is None:
            return None
        return -self.value if self.direction == DEBIT else self.value


def parse_amount(value: object) -> ParsedAmount:
    """Parse ``1,23,456.78 Cr`` and friends.

    Handles Indian digit grouping, currency symbols, ``Cr``/``Dr`` suffixes,
    bracketed negatives ``(450.00)``, and plain numbers. The sign is reported
    through ``direction`` rather than a negative value, because the schema keeps
    amounts positive and stores the direction separately.
    """
    if value is None or value is pd.NaT:
        return ParsedAmount(None)
    if isinstance(value, bool):
        return ParsedAmount(None)
    if isinstance(value, (int, float)):
        if pd.isna(value):
            return ParsedAmount(None)
        number = float(value)
        if number < 0:
            return ParsedAmount(abs(number), DEBIT)
        return ParsedAmount(number)

    text = _CURRENCY_RE.sub(" ", str(value)).strip()
    if not text or _DATE_LIKE_RE.match(text):
        return ParsedAmount(None)
    if "/" in text:
        # Slashes appear in dates and reference numbers, never in amounts.
        return ParsedAmount(None)

    direction: str | None = None

    # Bracketed negatives: (450.00)
    bracketed = text.startswith("(") and text.endswith(")")
    if bracketed:
        text = text[1:-1].strip()
        direction = DEBIT

    # Cr / Dr markers, which many banks print instead of a sign.
    stripped = text.rstrip(". ")
    if _CR_RE.search(stripped):
        direction = CREDIT
        text = _CR_RE.sub("", stripped).strip()
    elif _DR_RE.search(stripped):
        direction = DEBIT
        text = _DR_RE.sub("", stripped).strip()

    cleaned = _AMOUNT_CLEAN_RE.sub("", text)
    if cleaned in {"", "-", "+", ".", "-."}:
        return ParsedAmount(None, direction)

    # A trailing minus ("450.00-") is used by some core banking exports.
    trailing_minus = cleaned.endswith("-")
    cleaned = cleaned.rstrip("-+")
    if cleaned.count("-") > 1 or cleaned.count(".") > 1:
        return ParsedAmount(None, direction)

    try:
        number = float(cleaned)
    except ValueError:
        return ParsedAmount(None, direction)

    if trailing_minus or number < 0:
        direction = direction or DEBIT
        number = abs(number)

    return ParsedAmount(number, direction)


def parse_balance(value: object) -> float | None:
    """Parse a balance, keeping its sign (an overdrawn account is negative)."""
    return parse_amount(value).signed_value


def parse_amount_value(value: object) -> float | None:
    """``parse_amount`` when only the magnitude is wanted."""
    return parse_amount(value).value


# --------------------------------------------------------------------------- #
# Direction
# --------------------------------------------------------------------------- #

_DEBIT_WORDS = {"DEBIT", "DR", "D", "WITHDRAWAL", "WITHDRAWN", "PAID", "OUT", "-"}
_CREDIT_WORDS = {"CREDIT", "CR", "C", "DEPOSIT", "DEPOSITED", "RECEIVED", "IN", "+"}


def parse_direction(value: object) -> str | None:
    """Map whatever a bank calls debit/credit onto the schema vocabulary."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    token = str(value).strip().upper().rstrip(".")
    if token in _DEBIT_WORDS:
        return DEBIT
    if token in _CREDIT_WORDS:
        return CREDIT
    return None


def direction_from_columns(
    withdrawal: object, deposit: object
) -> tuple[float | None, str | None]:
    """Collapse separate withdrawal/deposit columns into (amount, direction).

    Most Indian statements use two columns and leave the unused one blank or
    zero. When both carry a value the larger one wins, which is what a human
    reading the row would conclude.
    """
    out = parse_amount(withdrawal).value
    inn = parse_amount(deposit).value

    has_out = out is not None and out != 0
    has_in = inn is not None and inn != 0

    if has_out and has_in:
        return (out, DEBIT) if out >= inn else (inn, CREDIT)  # type: ignore[operator]
    if has_out:
        return (out, DEBIT)
    if has_in:
        return (inn, CREDIT)
    return (None, None)


# --------------------------------------------------------------------------- #
# Balance check
# --------------------------------------------------------------------------- #


@dataclass
class BalanceCheck:
    """Result of walking the running balance down the statement.

    If ``previous_balance - debit`` (or ``+ credit``) does not land on the
    printed balance, a row was dropped, duplicated or misread. This is the
    cheapest way to catch a broken table extraction, so it runs on every upload.
    """

    checked: int = 0
    mismatches: int = 0
    #: Row positions (0-based, in date order) whose balance does not add up.
    mismatch_rows: list[int] = field(default_factory=list)
    #: Largest absolute discrepancy seen, in rupees.
    max_gap: float = 0.0
    #: True when the statement has no balance column to check against.
    skipped: bool = False
    reason: str = ""

    @property
    def mismatch_ratio(self) -> float:
        return self.mismatches / self.checked if self.checked else 0.0

    @property
    def passed(self) -> bool:
        return self.skipped or self.mismatches == 0

    def describe(self) -> str:
        if self.skipped:
            return f"Balance check skipped: {self.reason}"
        if self.mismatches == 0:
            return f"Balance check passed on {self.checked} rows"
        return (
            f"Balance check failed on {self.mismatches} of {self.checked} rows "
            f"({self.mismatch_ratio:.1%}); largest gap Rs {self.max_gap:,.2f}. "
            "Some rows were probably missed or duplicated during extraction."
        )


def check_running_balance(
    df: pd.DataFrame,
    *,
    tolerance: float | None = None,
) -> BalanceCheck:
    """Verify that each balance follows from the previous one.

    Rows are walked in the order they appear after sorting by date, which is how
    the bank printed them. Rows with no balance are skipped rather than failed,
    because some statements only print a balance at the end of a day.
    """
    settings = load_settings()
    if tolerance is None:
        tolerance = float(settings.get("parsing.balance_check_tolerance", 0.02))

    if "balance" not in df.columns or df.empty:
        return BalanceCheck(skipped=True, reason="no balance column in this statement")

    balances = pd.to_numeric(df["balance"], errors="coerce")
    if balances.notna().sum() < 2:
        return BalanceCheck(
            skipped=True, reason="fewer than two rows carry a balance"
        )

    amounts = pd.to_numeric(df["amount"], errors="coerce")
    directions = df["direction"].astype("string")

    result = BalanceCheck()
    previous: float | None = None
    previous_pos: int | None = None

    for pos in range(len(df)):
        balance = balances.iat[pos]
        if pd.isna(balance):
            continue
        if previous is None:
            previous, previous_pos = float(balance), pos
            continue

        amount = amounts.iat[pos]
        direction = directions.iat[pos]
        if pd.isna(amount) or pd.isna(direction):
            previous, previous_pos = float(balance), pos
            continue

        signed = -float(amount) if direction == DEBIT else float(amount)
        expected = previous + signed
        gap = abs(float(balance) - expected)

        result.checked += 1
        if gap > tolerance:
            result.mismatches += 1
            result.mismatch_rows.append(pos)
            result.max_gap = max(result.max_gap, gap)

        previous, previous_pos = float(balance), pos

    _ = previous_pos  # kept for clarity when debugging a failing statement
    return result


# --------------------------------------------------------------------------- #
# Deduplication
# --------------------------------------------------------------------------- #


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop rows whose ``txn_id`` was already seen.

    Uploading September-December and then November-February must not double the
    overlapping months. Returns the deduplicated frame and how many rows went.
    """
    if df.empty or "txn_id" not in df.columns:
        return df, 0
    before = len(df)
    out = df.drop_duplicates(subset=["txn_id"], keep="first")
    return out.reset_index(drop=True), before - len(out)


# --------------------------------------------------------------------------- #
# The main entry point
# --------------------------------------------------------------------------- #


def normalize(
    df: pd.DataFrame,
    *,
    bank: str | None = None,
    account_mask: str | None = None,
    dayfirst: bool | None = None,
    drop_unparseable: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Turn raw parser output into the typed schema.

    Returns the cleaned frame and a list of warnings describing anything that
    was dropped or looked wrong, so the upload page can show it instead of
    silently losing rows.
    """
    settings = load_settings()
    if dayfirst is None:
        dayfirst = bool(settings.get("parsing.date_dayfirst", True))

    warnings: list[str] = []
    out = df.copy()

    for column in RAW_COLUMNS:
        if column not in out.columns:
            out[column] = pd.NA

    # --- dates -----------------------------------------------------------
    out["date"] = [parse_date(v, dayfirst=dayfirst) for v in out["date"]]

    # --- amounts and direction -------------------------------------------
    parsed = [parse_amount(v) for v in out["amount"]]
    out["amount"] = [p.value for p in parsed]
    inferred_direction = [p.direction for p in parsed]

    explicit_direction = [parse_direction(v) for v in out["direction"]]
    out["direction"] = [
        explicit or inferred or DEBIT
        for explicit, inferred in zip(explicit_direction, inferred_direction, strict=True)
    ]

    # --- balance ----------------------------------------------------------
    out["balance"] = [parse_balance(v) for v in out["balance"]]

    # --- text fields ------------------------------------------------------
    out["narration"] = (
        out["narration"].astype("string").fillna("").map(lambda s: " ".join(s.split()))
    )
    if bank is not None:
        out["bank"] = bank
    out["bank"] = out["bank"].astype("string").fillna("UNKNOWN")
    if account_mask is not None:
        out["account_mask"] = account_mask
    out["account_mask"] = out["account_mask"].astype("string").fillna("")

    # --- drop rows that cannot be used ------------------------------------
    unusable = out["date"].isna() | out["amount"].isna() | (out["narration"] == "")
    zero_amount = out["amount"].fillna(1) == 0
    unusable = unusable | zero_amount

    if drop_unparseable and unusable.any():
        n_no_date = int(out.loc[unusable, "date"].isna().sum())
        n_no_amount = int(out.loc[unusable, "amount"].isna().sum())
        n_zero = int(zero_amount.sum())
        warnings.append(
            f"Dropped {int(unusable.sum())} unusable row(s): "
            f"{n_no_date} without a date, {n_no_amount} without an amount, "
            f"{n_zero} with a zero amount."
        )
        out = out.loc[~unusable]

    out = out.sort_values("date", kind="stable").reset_index(drop=True)

    # --- identity and dedupe ---------------------------------------------
    out["txn_id"] = [
        make_txn_id(row.date, row.amount, row.narration, row.balance, row.account_mask)
        for row in out.itertuples(index=False)
    ]
    out, n_dupes = deduplicate(out)
    if n_dupes:
        warnings.append(f"Removed {n_dupes} duplicate transaction(s) already seen.")

    # --- balance sanity check --------------------------------------------
    check = check_running_balance(out)
    if not check.passed:
        limit = float(settings.get("parsing.max_balance_mismatch_ratio", 0.05))
        message = check.describe()
        if check.mismatch_ratio > limit:
            message += " This exceeds the acceptable threshold - review the parser."
        warnings.append(message)

    out = ensure_columns(out)
    out = coerce_dtypes(out)
    return out, warnings


__all__ = [
    "BalanceCheck",
    "ParsedAmount",
    "check_running_balance",
    "deduplicate",
    "direction_from_columns",
    "normalize",
    "parse_amount",
    "parse_amount_value",
    "parse_balance",
    "parse_date",
    "parse_direction",
]
