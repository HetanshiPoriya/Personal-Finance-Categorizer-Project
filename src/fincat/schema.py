"""The unified transaction schema.

Every parser, whatever bank or file format it reads, must emit a DataFrame with
these columns and dtypes. Downstream code (features, categorizer, analytics,
storage) is written against this contract only.
"""

from __future__ import annotations

import hashlib
from typing import Final

import pandas as pd

DEBIT: Final = "DEBIT"
CREDIT: Final = "CREDIT"
DIRECTIONS: Final = (DEBIT, CREDIT)

# Payment modes extracted from narrations.
MODES: Final = (
    "UPI",
    "CARD",
    "POS",
    "NEFT",
    "IMPS",
    "RTGS",
    "ATM",
    "ACH",
    "CHEQUE",
    "INTEREST",
    "CHARGES",
    "OTHER",
)

#: Columns a parser must produce (the "raw" contract).
RAW_COLUMNS: Final = (
    "date",
    "narration",
    "amount",
    "direction",
    "balance",
    "bank",
    "account_mask",
)

#: Columns added by narration feature extraction.
FEATURE_COLUMNS: Final = (
    "mode",
    "merchant",
    "merchant_raw",
    "upi_handle",
    "is_person",
    "counterparty_ref",
)

#: Columns added by the categorizer.
CATEGORY_COLUMNS: Final = (
    "category",
    "category_source",
    "confidence",
)

#: Columns added by the analytics engine.
ANALYTICS_COLUMNS: Final = (
    "is_recurring",
    "is_anomaly",
    "anomaly_reason",
)

#: Full column order used in storage and the UI.
ALL_COLUMNS: Final = (
    ("txn_id",)
    + RAW_COLUMNS
    + FEATURE_COLUMNS
    + CATEGORY_COLUMNS
    + ANALYTICS_COLUMNS
)

#: Pandas dtypes for the full schema.
DTYPES: Final = {
    "txn_id": "string",
    "date": "datetime64[ns]",
    "narration": "string",
    "amount": "float64",
    "direction": "string",
    "balance": "float64",
    "bank": "string",
    "account_mask": "string",
    "mode": "string",
    "merchant": "string",
    "merchant_raw": "string",
    "upi_handle": "string",
    "is_person": "boolean",
    "counterparty_ref": "string",
    "category": "string",
    "category_source": "string",
    "confidence": "float64",
    "is_recurring": "boolean",
    "is_anomaly": "boolean",
    "anomaly_reason": "string",
}

#: Where a category came from, in precedence order.
SOURCE_USER: Final = "USER"
SOURCE_RULE: Final = "RULE"
SOURCE_MERCHANT: Final = "MERCHANT"
SOURCE_KEYWORD: Final = "KEYWORD"
SOURCE_MODEL: Final = "MODEL"
SOURCE_FALLBACK: Final = "FALLBACK"

CATEGORY_SOURCES: Final = (
    SOURCE_USER,
    SOURCE_RULE,
    SOURCE_MERCHANT,
    SOURCE_KEYWORD,
    SOURCE_MODEL,
    SOURCE_FALLBACK,
)


def make_txn_id(
    date: object,
    amount: object,
    narration: object,
    balance: object = None,
    account_mask: object = "",
) -> str:
    """Deterministic transaction id.

    Built from the fields a bank cannot change between two exports of the same
    statement, so re-uploading an overlapping statement produces the same id and
    the row is deduplicated instead of doubled.

    ``balance`` is included because two genuinely distinct transactions can share
    a date, amount and narration (two ₹50 chai payments to the same shop on the
    same day); their running balances differ. When a statement has no balance
    column the id falls back to the other fields, so such a pair would collapse
    into one row - accepted, since without a balance there is nothing to tell
    them apart.
    """
    date_str = ""
    if date is not None and not (isinstance(date, float) and pd.isna(date)):
        ts = pd.Timestamp(date)  # type: ignore[arg-type]
        if not pd.isna(ts):
            date_str = ts.strftime("%Y-%m-%d")

    def _num(value: object) -> str:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return ""
        try:
            return f"{float(value):.2f}"  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return str(value)

    narration_norm = " ".join(str(narration or "").upper().split())

    payload = "|".join(
        [
            date_str,
            _num(amount),
            narration_norm,
            _num(balance),
            str(account_mask or "").upper(),
        ]
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def empty_frame(columns: tuple[str, ...] = ALL_COLUMNS) -> pd.DataFrame:
    """An empty DataFrame with the right columns and dtypes."""
    df = pd.DataFrame({col: pd.Series(dtype=DTYPES.get(col, "object")) for col in columns})
    return df


def ensure_columns(df: pd.DataFrame, columns: tuple[str, ...] = ALL_COLUMNS) -> pd.DataFrame:
    """Add any missing columns as nulls and order them canonically.

    Extra columns the caller added are kept, after the canonical ones.
    """
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            # An all-null series of the right dtype: NaN for float, NaT for
            # datetime, <NA> for string/boolean. Passing pd.NA explicitly would
            # fail for float64, so let pandas pick the dtype's own null.
            out[col] = pd.Series(index=out.index, dtype=DTYPES.get(col, "object"))
    extras = [c for c in out.columns if c not in columns]
    return out[list(columns) + extras]


def coerce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the schema dtypes to whichever schema columns are present."""
    out = df.copy()
    for col, dtype in DTYPES.items():
        if col not in out.columns:
            continue
        try:
            if dtype == "datetime64[ns]":
                out[col] = pd.to_datetime(out[col], errors="coerce")
            elif dtype == "float64":
                out[col] = pd.to_numeric(out[col], errors="coerce")
            elif dtype == "boolean":
                out[col] = out[col].astype("boolean")
            else:
                out[col] = out[col].astype(dtype)
        except (TypeError, ValueError):
            # Leave the column as-is; validate() will report the problem.
            continue
    return out


class SchemaError(ValueError):
    """Raised when a DataFrame does not satisfy the raw parser contract."""


def validate_raw(df: pd.DataFrame, *, strict: bool = True) -> list[str]:
    """Check a parser's output against the raw contract.

    Returns a list of human-readable problems. With ``strict`` it raises
    :class:`SchemaError` instead of returning a non-empty list.
    """
    problems: list[str] = []

    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        problems.append(f"missing required columns: {', '.join(missing)}")
        if strict:
            raise SchemaError("; ".join(problems))
        return problems

    if len(df) == 0:
        problems.append("no transactions were parsed")

    if df["date"].isna().any():
        problems.append(f"{int(df['date'].isna().sum())} rows have no usable date")

    narration_blank = df["narration"].isna() | (
        df["narration"].astype("string").str.strip() == ""
    )
    if narration_blank.any():
        problems.append(f"{int(narration_blank.sum())} rows have a blank narration")

    amounts = pd.to_numeric(df["amount"], errors="coerce")
    if amounts.isna().any():
        problems.append(f"{int(amounts.isna().sum())} rows have a non-numeric amount")
    if (amounts.fillna(0) < 0).any():
        problems.append(
            f"{int((amounts.fillna(0) < 0).sum())} rows have a negative amount "
            "(use direction=DEBIT instead of a negative number)"
        )
    if (amounts.fillna(1) == 0).any():
        problems.append(f"{int((amounts.fillna(1) == 0).sum())} rows have a zero amount")

    bad_dir = ~df["direction"].astype("string").isin(DIRECTIONS)
    if bad_dir.any():
        seen = sorted(set(df.loc[bad_dir, "direction"].dropna().astype(str)))
        problems.append(f"invalid direction values: {seen or ['<null>']}")

    if strict and problems:
        raise SchemaError("; ".join(problems))
    return problems


__all__ = [
    "ALL_COLUMNS",
    "ANALYTICS_COLUMNS",
    "CATEGORY_COLUMNS",
    "CATEGORY_SOURCES",
    "CREDIT",
    "DEBIT",
    "DIRECTIONS",
    "DTYPES",
    "FEATURE_COLUMNS",
    "MODES",
    "RAW_COLUMNS",
    "SOURCE_FALLBACK",
    "SOURCE_KEYWORD",
    "SOURCE_MERCHANT",
    "SOURCE_MODEL",
    "SOURCE_RULE",
    "SOURCE_USER",
    "SchemaError",
    "coerce_dtypes",
    "empty_frame",
    "ensure_columns",
    "make_txn_id",
    "validate_raw",
]
