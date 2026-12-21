"""Merchant name cleaning and normalization.

The same shop reaches the statement under many spellings: ``SWIGGY``,
``SWIGY``, ``SWIGGY INSTAMART``, ``BUNDL TECHNOLOGIES PRIVATE LIMITED``. All of
them must collapse onto one canonical name, otherwise per-merchant totals,
recurring detection and the merchant dictionary all fragment.

Two stages:

1. :func:`clean_merchant` strips the noise banks add - reference numbers, legal
   suffixes, city names, payment-rail words.
2. :func:`normalize_merchant` maps the cleaned name onto a canonical merchant
   from ``merchants.yaml``, exactly where possible and by fuzzy match otherwise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from rapidfuzz import fuzz, process

from fincat.config import load_merchants, load_settings

#: Company-form suffixes that carry no information about which shop it was.
LEGAL_SUFFIXES = (
    "PRIVATE LIMITED",
    "PVT LIMITED",
    "PRIVATE LTD",
    "PVT LTD",
    "PVTLTD",
    "LIMITED",
    "LTD",
    "LLP",
    "INDIA",
    "INC",
    "CORP",
    "CORPORATION",
    "COMPANY",
    "CO",
    "ENTERPRISES",
    "ENTERPRISE",
    "TECHNOLOGIES",
    "TECHNOLOGY",
    "SOLUTIONS",
    "SERVICES",
    "RETAIL",
    "STORES",
    "STORE",
    "ONLINE",
    "DIGITAL",
    "PAYMENTS",
    "PAYMENT",
)

#: Bank and PSP names. These appear in almost every UPI narration as the rail
#: that carried the money, not as the party that received it:
#: ``UPI-VIKRAM SINGH-9879852004@apl-SBIN0000001-...-Paytm`` names three banks
#: and no merchant.
#:
#: They are *not* in RAIL_WORDS, because they must survive cleaning: several
#: real merchants are a bank name plus a distinguishing word (``HDFC ERGO``,
#: ``SBI CARD``, ``ICICI PRUDENTIAL``), and stripping the bank would destroy
#: them. They are rejected only when a bank name is the *whole* of the merchant
#: candidate.
#:
#: Without this, a bare ``HDFC`` fuzzy-matched the alias ``HDFCL`` at 88.9 -
#: one character of difference in a five-character string is cheap enough to
#: clear the threshold - and every narration mentioning HDFC as the rail was
#: confidently categorized as an EMI payment.
BANK_WORDS = frozenset(
    {
        "HDFC", "ICICI", "SBI", "SBIN", "AXIS", "KOTAK", "YESBANK", "YES",
        "IDFC", "INDUSIND", "BOB", "PNB", "CANARA", "UNION", "RBL", "IDBI",
        "FEDERAL", "KARNATAKA", "UCO", "CBI", "IOB", "BANDHAN", "AUBANK",
        "PAYTM", "PHONEPE", "GPAY", "AMAZONPAY", "MOBIKWIK", "FREECHARGE",
        "BHIM", "JUPITER", "FI", "NIYO", "SLICE",
        "BANK", "BANKLTD",
    }
)

#: Payment-rail words that appear inside narrations but are not merchant names.
RAIL_WORDS = frozenset(
    {
        "UPI",
        "POS",
        "NEFT",
        "IMPS",
        "RTGS",
        "ACH",
        "NACH",
        "ECS",
        "ATM",
        "ATW",
        "NWD",
        "CWDR",
        "VIN",
        "DR",
        "CR",
        "P2M",
        "P2A",
        "TPT",
        "MMT",
        "INB",
        "TO",
        "BY",
        "TRANSFER",
        "PAYMENT",
        "PAY",
        "PAID",
        "TXN",
        "TRF",
        "REF",
        "NO",
        "DEBIT",
        "CREDIT",
        "FROM",
        "PHONE",
        "NA",
        "COM",
        "IN",
    }
)

#: Indian city names that trail POS narrations.
CITY_WORDS = frozenset(
    {
        "MUMBAI",
        "PUNE",
        "BENGALURU",
        "BANGALORE",
        "DELHI",
        "NEWDELHI",
        "GURGAON",
        "GURUGRAM",
        "NOIDA",
        "HYDERABAD",
        "CHENNAI",
        "KOLKATA",
        "AHMEDABAD",
        "SURAT",
        "JAIPUR",
        "LUCKNOW",
        "KANPUR",
        "NAGPUR",
        "INDORE",
        "THANE",
        "BHOPAL",
        "PATNA",
        "VADODARA",
        "KOCHI",
        "COIMBATORE",
        "CHANDIGARH",
        "MYSURU",
        "MYSORE",
    }
)

_LEGAL_RE = re.compile(
    r"\b(" + "|".join(sorted((s.replace(" ", r"\s+") for s in LEGAL_SUFFIXES), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_NON_WORD_RE = re.compile(r"[^A-Z0-9&\s]+")
_LONG_DIGITS_RE = re.compile(r"\b\d{4,}\b")
_MIXED_ALNUM_RE = re.compile(r"\b(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{6,}\b")
_MASKED_CARD_RE = re.compile(r"\b[X\*]{2,}\d*\b|\b\d{2,}[X\*]{2,}\d*\b")
_SPACES_RE = re.compile(r"\s+")
_SPACES = _SPACES_RE


def clean_merchant(text: object) -> str:
    """Strip bank noise from a merchant string.

    Removes masked card numbers, long reference numbers, mixed letter-digit
    reference codes, legal suffixes, payment-rail words and trailing city names.
    Short digit groups are kept, because a few merchant names genuinely contain
    them (``1MG``, ``ZEE5``, ``BOX8``).
    """
    if text is None:
        return ""
    upper = str(text).upper()

    upper = _MASKED_CARD_RE.sub(" ", upper)
    upper = _MIXED_ALNUM_RE.sub(" ", upper)
    upper = _LONG_DIGITS_RE.sub(" ", upper)
    upper = _NON_WORD_RE.sub(" ", upper)
    upper = _LEGAL_RE.sub(" ", upper)

    tokens = [t for t in upper.split() if t and t not in RAIL_WORDS]

    # City names only count as noise at the end, where banks append them; a city
    # can be part of a name ("BANGALORE METRO RAIL").
    while len(tokens) > 1 and tokens[-1] in CITY_WORDS:
        tokens.pop()

    # A bare number left on its own is a reference, not a merchant.
    tokens = [t for t in tokens if not t.isdigit() or len(t) <= 2]

    return _SPACES_RE.sub(" ", " ".join(tokens)).strip()


@dataclass(frozen=True)
class MerchantMatch:
    """The outcome of mapping a raw merchant string to a canonical name."""

    #: Canonical merchant name, or the cleaned string when nothing matched.
    name: str
    #: The cleaned-but-unmatched string, always populated.
    cleaned: str
    #: Default category from the dictionary, if the merchant is known.
    category: str | None = None
    #: 0-100; 100 for an exact alias hit, 0 when unmatched.
    score: float = 0.0
    #: "exact", "fuzzy", "handle" or "unmatched".
    how: str = "unmatched"

    @property
    def is_known(self) -> bool:
        return self.how != "unmatched"


def _alias_coverage(probe: str, alias: str) -> float:
    """Share of the *alias's* tokens that the probe accounts for.

    ``token_set_ratio`` returns a perfect 100 whenever one string's tokens are a
    subset of the other's, in either direction, and only one of those directions
    is a real match.

    Extra words in the *probe* are fine: ``SWIGGY INSTAMART`` is Swiggy. Extra
    words in the *alias* are not: ``PAYTM`` is not ``PAYTM FASTAG``, because
    FASTAG is the part that identifies the merchant. Unchecked, a bare ``SBI``
    scored 100 against ``SBI CARD``, ``SBI MUTUAL FUND`` and ``SBI FUNDS`` at
    once - three different categories - and the winner was whichever the
    library happened to return first.

    The alias is cleaned the same way the probe was, so generic store words are
    not held against it. ``MORE RETAIL`` cleans to ``MORE``, which is what a
    narration reading ``MORE RETAIL DELHI`` also cleans to; comparing a cleaned
    probe against an uncleaned alias would reject that genuine match while
    still letting ``PAYTM FASTAG`` through, since FASTAG is not generic.
    """
    probe_tokens = [t for t in probe.upper().split() if t]
    alias_tokens = [t for t in clean_merchant(alias).upper().split() if t]
    if not alias_tokens:
        # The alias was entirely generic; fall back to its raw tokens rather
        # than treating it as vacuously covered.
        alias_tokens = [t for t in alias.upper().split() if t]
    if not alias_tokens:
        return 0.0
    covered = sum(
        1
        for token in alias_tokens
        if any(fuzz.ratio(token, candidate) >= 85 for candidate in probe_tokens)
    )
    return covered / len(alias_tokens)


@lru_cache(maxsize=4096)
def _fuzzy_lookup(cleaned: str, threshold: int, min_length: int) -> tuple[str, float] | None:
    """Best fuzzy alias match for a cleaned merchant string, or None."""
    if len(cleaned) < min_length:
        return None
    aliases = load_merchants().all_aliases
    if not aliases:
        return None
    # token_set_ratio handles extra words ("SWIGGY INSTAMART" vs "SWIGGY") and
    # reordering, which is how merchant strings actually vary.
    #
    # Several candidates are considered rather than one, because the top scorer
    # can be rejected by the coverage check below while a genuine match sits
    # just under it.
    hits = process.extract(cleaned, aliases, scorer=fuzz.token_set_ratio, limit=10)
    for alias, score, _index in hits:
        if score < threshold:
            break
        if _alias_coverage(cleaned, alias) < 0.999:
            continue
        return alias, float(score)
    return None


def normalize_merchant(
    raw: object,
    *,
    upi_handle: str | None = None,
    threshold: int | None = None,
) -> MerchantMatch:
    """Map a raw merchant string onto a canonical merchant.

    ``upi_handle`` is used as a second chance: a company handle normally
    contains the brand (``swiggy.food@ybl``), so a narration whose merchant text
    was mangled can still be identified from its handle.
    """
    settings = load_settings()
    if threshold is None:
        threshold = int(settings.get("merchant_matching.fuzzy_threshold", 88))
    min_length = int(settings.get("merchant_matching.min_token_length", 4))

    merchants = load_merchants()
    cleaned = clean_merchant(raw)

    # Try the dictionary on the lightly normalized string before the cleaned
    # one. Cleaning strips words such as TECHNOLOGIES and RETAIL, which are
    # noise in general but part of several real aliases ("BUNDL TECHNOLOGIES",
    # "AVENUE SUPERMARTS"), so cleaning first would lose an exact hit.
    lightly = _SPACES.sub(" ", str(raw or "").upper()).strip()
    for candidate in (lightly, cleaned):
        if not candidate:
            continue
        canonical = merchants.canonical(candidate)
        if canonical:
            return MerchantMatch(
                name=canonical,
                cleaned=cleaned or candidate,
                category=merchants.category_for(canonical),
                score=100.0,
                how="exact",
            )

    if upi_handle:
        local = upi_handle.split("@")[0]
        # Handles are lower-case and punctuated; clean them the same way.
        handle_cleaned = clean_merchant(local.replace(".", " ").replace("-", " ").replace("_", " "))
        for candidate in (handle_cleaned, *handle_cleaned.split()):
            if not candidate:
                continue
            canonical = merchants.canonical(candidate)
            if canonical:
                return MerchantMatch(
                    name=canonical,
                    cleaned=cleaned or handle_cleaned,
                    category=merchants.category_for(canonical),
                    score=100.0,
                    how="handle",
                )

    # A bank name on its own is the rail, not the payee. It is only rejected
    # here, after the exact lookups above, so a bank that really is a listed
    # merchant still resolves - and only when the bank name is the whole
    # candidate, so HDFC ERGO and SBI CARD are untouched.
    if cleaned and cleaned in BANK_WORDS:
        return MerchantMatch(name=cleaned, cleaned=cleaned, category=None, score=0.0)

    if cleaned:
        hit = _fuzzy_lookup(cleaned, threshold, min_length)
        if hit is not None:
            alias, score = hit
            canonical = merchants.canonical(alias) or alias
            return MerchantMatch(
                name=canonical,
                cleaned=cleaned,
                category=merchants.category_for(canonical),
                score=score,
                how="fuzzy",
            )

    return MerchantMatch(name=cleaned, cleaned=cleaned, category=None, score=0.0)


def clear_cache() -> None:
    """Drop the fuzzy-match cache (after editing ``merchants.yaml``)."""
    _fuzzy_lookup.cache_clear()


__all__ = [
    "BANK_WORDS",
    "CITY_WORDS",
    "LEGAL_SUFFIXES",
    "RAIL_WORDS",
    "MerchantMatch",
    "clean_merchant",
    "clear_cache",
    "normalize_merchant",
]
