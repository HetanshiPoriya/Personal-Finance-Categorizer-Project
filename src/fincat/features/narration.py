"""Narration parsing: noisy bank text to structured fields.

A narration is the only description of a transaction a bank gives, and each rail
formats it differently:

    UPI/DR/412345678901/SWIGGY/YESB/swiggy.food@ybl/Pay   -> UPI, SWIGGY
    UPI-ZOMATO LTD-zomato@hdfcbank-HDFC0000001-412345     -> UPI, ZOMATO
    POS 4321XXXX DMART AVENUE SUPERMARKETS                -> CARD, DMART
    ACH D- TP ACH ICICIBANK-LOAN123                       -> ACH, ICICI LOAN
    NEFT-SBIN0001234-RAHUL SHARMA-SALARY                  -> NEFT, person
    ATW-512345XXXXXX1234-S1ANMU12-MUMBAI                  -> ATM, no merchant

What comes out of here is what the categorizer actually learns from, so the
quality of this module sets the ceiling on classification accuracy.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import pandas as pd

from fincat.config import load_merchants
from fincat.features.merchant_normalizer import clean_merchant, normalize_merchant

# --------------------------------------------------------------------------- #
# Payment mode
# --------------------------------------------------------------------------- #

#: (mode, pattern) in precedence order - the first match wins, so the more
#: specific rails are listed before the catch-alls.
MODE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("ATM", r"\b(ATW|ATM|NWD|CWDR|CASH\s*WDL|CASH\s*WITHDRAWAL|ATM\s*CASH)\b"),
    ("UPI", r"\b(UPI|BHIM|P2M|P2A)\b|@[a-z]{2,}\b"),
    ("IMPS", r"\bIMPS\b"),
    ("NEFT", r"\bNEFT\b"),
    ("RTGS", r"\bRTGS\b"),
    ("ACH", r"\b(ACH|NACH|ECS|SI\s*DEBIT|AUTO\s*DEBIT|MANDATE)\b"),
    ("POS", r"\b(POS|VIN|ECOM|E-COM|SWIPE)\b"),
    ("CHEQUE", r"\b(CHQ|CHEQUE|CLG|CTS)\b"),
    ("INTEREST", r"\b(INT\.?CR|INTEREST|INT\.?PD)\b"),
    ("CHARGES", r"\b(CHRG|CHARGES|CHARGE|FEE|GST|PENALTY|AMB)\b"),
    ("CARD", r"\b(CARD|DEBIT\s*CARD|CREDIT\s*CARD|VISA|MASTERCARD|RUPAY)\b"),
)

_MODE_RES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (mode, re.compile(pattern, re.IGNORECASE)) for mode, pattern in MODE_PATTERNS
)

#: A bare merchant domain with no rail word, e.g. "NETFLIX.COM" - these are card
#: transactions in practice.
_DOMAIN_RE = re.compile(r"^[A-Z0-9][A-Z0-9 .&-]*\.(COM|IN|CO|NET|ORG)\b", re.IGNORECASE)


def detect_mode(narration: object) -> str:
    """Identify the payment rail from a narration."""
    text = str(narration or "")
    if not text.strip():
        return "OTHER"
    for mode, pattern in _MODE_RES:
        if pattern.search(text):
            return mode
    if _DOMAIN_RE.match(text.strip()):
        return "CARD"
    return "OTHER"


# --------------------------------------------------------------------------- #
# UPI handle
# --------------------------------------------------------------------------- #

#: A UPI handle is local@psp. The local part allows dots and underscores but
#: NOT hyphens: banks use the hyphen as a field separator, so allowing it makes
#: "UPI-ZOMATO LTD-zomato@hdfcbank" capture "ltd-zomato" as the local part.
#: The PSP part is letters only (@ybl, @okaxis, @hdfcbank).
_HANDLE_RE = re.compile(r"([A-Za-z0-9][A-Za-z0-9._]{1,48})@([A-Za-z]{2,20})\b")

_PHONE_LOCAL_RE = re.compile(r"^(?:\+?91)?([6-9]\d{9})$")


def extract_upi_handle(narration: object) -> str:
    """Return the UPI handle in a narration, lower-cased, or ``""``."""
    match = _HANDLE_RE.search(str(narration or ""))
    if not match:
        return ""
    return f"{match.group(1)}@{match.group(2)}".lower()


def handle_is_person(handle: str) -> bool:
    """Whether a UPI handle looks like an individual rather than a business.

    Two signals: the local part is a phone number, or it is a plain personal
    name on a consumer PSP suffix. Business handles normally carry the brand and
    often a word such as ``pay``, ``bills`` or ``store``.
    """
    if not handle or "@" not in handle:
        return False
    local, _, psp = handle.partition("@")
    if _PHONE_LOCAL_RE.match(local.replace(".", "").replace("-", "")):
        return True

    merchants = load_merchants()
    consumer_psp = f"@{psp}" in merchants.person_handle_hints

    # If the handle names a known merchant it is a business whatever the PSP.
    cleaned = clean_merchant(local.replace(".", " ").replace("_", " ").replace("-", " "))
    for candidate in (cleaned, *cleaned.split()):
        if candidate and merchants.canonical(candidate):
            return False

    business_words = ("PAY", "BILLS", "STORE", "SHOP", "MART", "FOOD", "ONLINE", "RETAIL", "INDIA")
    if any(word in cleaned for word in business_words):
        return False

    return consumer_psp


# --------------------------------------------------------------------------- #
# Merchant candidate extraction
# --------------------------------------------------------------------------- #

#: Narrations are delimited by slashes, hyphens or pipes depending on the bank.
_SPLIT_RE = re.compile(r"[/|]+|\s-\s|(?<=[A-Za-z0-9])-(?=[A-Za-z])")

#: Tokens that are structural, not merchant names.
_STRUCTURAL = frozenset(
    {
        "UPI",
        "DR",
        "CR",
        "P2M",
        "P2A",
        "POS",
        "VIN",
        "NEFT",
        "IMPS",
        "RTGS",
        "ACH",
        "NACH",
        "ECS",
        "ATW",
        "ATM",
        "NWD",
        "TO TRANSFER",
        "BY TRANSFER",
        "TRANSFER",
        "INB",
        "TPT",
        "PAYMENT FROM PHONE",
        "PAYMENT",
        "PAY",
        "NA",
        "UPI DR",
        "UPI CR",
        "DEBIT",
        "CREDIT",
        "TP",
        "SI",
    }
)

#: An IFSC code: four letters, a zero, then six alphanumerics.
_IFSC_RE = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")
#: A bank code fragment used in UPI narrations, e.g. "YESB", "HDFC".
_BANKCODE_RE = re.compile(r"^(YESB|HDFC|ICIC|SBIN|UTIB|KKBK|PYTM|AXIS|BARB|PUNB|CNRB|IDIB|IOBA)\d*$")


def _candidate_segments(narration: str) -> list[str]:
    """Split a narration into segments that might name the merchant."""
    segments = [s.strip() for s in _SPLIT_RE.split(narration) if s and s.strip()]
    out: list[str] = []
    for segment in segments:
        upper = segment.upper().strip()
        if not upper or upper in _STRUCTURAL:
            continue
        if _IFSC_RE.match(upper.replace(" ", "")):
            continue
        if _BANKCODE_RE.match(upper.replace(" ", "")):
            continue
        if "@" in upper:  # the handle is extracted separately
            continue
        if upper.isdigit():
            continue
        out.append(segment)
    return out


def extract_merchant_candidate(narration: object) -> str:
    """Best guess at the merchant text inside a narration.

    Picks the segment that survives cleaning with the most alphabetic content,
    which beats "take the second field" because field order differs by bank.
    """
    text = str(narration or "")
    if not text.strip():
        return ""

    segments = _candidate_segments(text)
    if not segments:
        return clean_merchant(text)

    merchants = load_merchants()

    # A segment that matches the merchant dictionary outright is the answer.
    for segment in segments:
        cleaned = clean_merchant(segment)
        if cleaned and merchants.canonical(cleaned):
            return cleaned

    scored: list[tuple[int, int, str]] = []
    for index, segment in enumerate(segments):
        cleaned = clean_merchant(segment)
        if not cleaned:
            continue
        letters = sum(ch.isalpha() for ch in cleaned)
        # Earlier segments are slightly preferred: banks put the counterparty
        # near the front, and trailing segments are usually notes.
        scored.append((letters, -index, cleaned))

    if not scored:
        return clean_merchant(text)
    scored.sort(reverse=True)
    return scored[0][2]


# --------------------------------------------------------------------------- #
# The full feature set
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class NarrationFeatures:
    """Everything extracted from one narration."""

    mode: str
    merchant: str
    merchant_raw: str
    upi_handle: str
    is_person: bool
    #: Dictionary category for the merchant, when it is a known one.
    merchant_category: str | None = None
    #: How the merchant was identified: exact, fuzzy, handle or unmatched.
    match_how: str = "unmatched"
    match_score: float = 0.0

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def parse_narration(narration: object) -> NarrationFeatures:
    """Extract mode, merchant, UPI handle and person-ness from a narration."""
    text = str(narration or "")
    mode = detect_mode(text)
    handle = extract_upi_handle(text)
    candidate = extract_merchant_candidate(text)

    # An ATM withdrawal has no merchant: whatever is in the narration is a
    # terminal id and a city, and treating it as a merchant would create
    # hundreds of one-off "merchants".
    if mode == "ATM":
        return NarrationFeatures(
            mode=mode,
            merchant="ATM WITHDRAWAL",
            merchant_raw=candidate,
            upi_handle=handle,
            is_person=False,
            merchant_category="Cash",
            match_how="exact",
            match_score=100.0,
        )

    match = normalize_merchant(candidate, upi_handle=handle)
    is_person = handle_is_person(handle)

    # A named individual on a person-to-person rail, with no merchant match.
    if not is_person and not match.is_known and mode in {"NEFT", "IMPS", "UPI"}:
        words = match.cleaned.split()
        looks_like_a_name = 2 <= len(words) <= 4 and all(w.isalpha() for w in words)
        if looks_like_a_name and handle == "":
            is_person = True

    merchant = match.name or candidate
    if is_person and not match.is_known:
        # Keep the person's name out of the merchant field used for grouping,
        # so peer transfers do not masquerade as hundreds of merchants.
        merchant = "PERSON"

    return NarrationFeatures(
        mode=mode,
        merchant=merchant,
        merchant_raw=match.cleaned or candidate,
        upi_handle=handle,
        is_person=is_person,
        merchant_category=match.category,
        match_how=match.how,
        match_score=match.score,
    )


def add_features(df: pd.DataFrame, *, narration_column: str = "narration") -> pd.DataFrame:
    """Add the narration feature columns to a transactions frame."""
    out = df.copy()
    if out.empty:
        for column in (
            "mode",
            "merchant",
            "merchant_raw",
            "upi_handle",
            "is_person",
            "counterparty_ref",
        ):
            if column not in out.columns:
                out[column] = pd.Series(dtype="object")
        return out

    features = [parse_narration(n) for n in out[narration_column]]

    out["mode"] = [f.mode for f in features]
    out["merchant"] = [f.merchant for f in features]
    out["merchant_raw"] = [f.merchant_raw for f in features]
    out["upi_handle"] = [f.upi_handle for f in features]
    out["is_person"] = [f.is_person for f in features]
    # What to group a counterparty by.
    #
    # A merchant that resolved to a canonical dictionary name is the better key:
    # it has already collapsed every spelling variant onto one name, and a
    # merchant can pay through several handles. Grouping those by handle splits
    # one subscription into separate series and the recurring detector then sees
    # two payments where there were six, finding nothing.
    #
    # For an unresolved merchant the handle is the stabler of the two, since the
    # printed name is whatever the bank chose to put in the narration.
    out["counterparty_ref"] = [
        f.merchant
        if (f.merchant_category and f.merchant not in {"PERSON", ""})
        else (f.upi_handle or f.merchant)
        for f in features
    ]
    out["merchant_category"] = [f.merchant_category for f in features]
    out["merchant_match"] = [f.match_how for f in features]

    return out


def amount_bucket(amount: object) -> str:
    """A coarse amount band, used as a text feature by the categorizer.

    Rent and a cup of chai are never the same category, and a bucket lets a
    text model use that without the brittleness of a raw number in a string.
    """
    try:
        value = float(amount)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "unknown"
    if pd.isna(value):
        return "unknown"
    for limit, label in (
        (100, "tiny"),
        (500, "small"),
        (2_000, "medium"),
        (10_000, "large"),
        (50_000, "very_large"),
    ):
        if value < limit:
            return label
    return "huge"


__all__ = [
    "MODE_PATTERNS",
    "NarrationFeatures",
    "add_features",
    "amount_bucket",
    "detect_mode",
    "extract_merchant_candidate",
    "extract_upi_handle",
    "handle_is_person",
    "parse_narration",
]
