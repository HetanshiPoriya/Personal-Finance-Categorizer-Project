"""Layers 1 and 2 of the categorizer: user rules and the merchant dictionary.

The layering exists because a model is the wrong tool for most transactions:

* A user rule is a fact the person told us ("anything to rahul@okaxis is Rent").
  Overriding it with a prediction would be a bug, so it always wins.
* A dictionary hit on a known merchant is near-certain. Sending ``NETFLIX`` to a
  classifier adds latency and a chance of being wrong for nothing.
* The model handles what is left: unseen merchants and odd narrations.

Only the leftovers reach the model, which is also why the model's accuracy on
unseen merchants is the number that matters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

import pandas as pd

from fincat.config import load_categories, load_merchants
from fincat.features.narration import parse_narration
from fincat.schema import (
    CREDIT,
    SOURCE_KEYWORD,
    SOURCE_MERCHANT,
    SOURCE_RULE,
)


class MatchOn(str, Enum):
    """What a user rule matches against."""

    MERCHANT = "MERCHANT"
    UPI_HANDLE = "UPI_HANDLE"
    KEYWORD = "KEYWORD"

    @classmethod
    def parse(cls, value: object) -> MatchOn:
        text = str(value or "").strip().upper()
        try:
            return cls(text)
        except ValueError as exc:
            raise ValueError(
                f"Unknown rule type {value!r}. Use one of: {[m.value for m in cls]}"
            ) from exc


@dataclass(frozen=True)
class UserRule:
    """A categorization rule the user created, directly or by correcting a row."""

    match_on: MatchOn
    pattern: str
    category: str
    rule_id: int | None = None

    def __post_init__(self) -> None:
        if not str(self.pattern).strip():
            raise ValueError("A user rule needs a non-empty pattern")
        if not load_categories().get(self.category):
            raise ValueError(f"Unknown category in rule: {self.category!r}")

    @property
    def normalized_pattern(self) -> str:
        return str(self.pattern).strip().upper()

    def matches(self, *, merchant: str, upi_handle: str, narration: str) -> bool:
        """Whether this rule applies to a transaction."""
        pattern = self.normalized_pattern
        if self.match_on is MatchOn.MERCHANT:
            return str(merchant or "").strip().upper() == pattern
        if self.match_on is MatchOn.UPI_HANDLE:
            return str(upi_handle or "").strip().upper() == pattern
        # KEYWORD: a substring of the narration, case-insensitive.
        return pattern in str(narration or "").upper()

    def describe(self) -> str:
        label = {
            MatchOn.MERCHANT: "merchant is",
            MatchOn.UPI_HANDLE: "UPI handle is",
            MatchOn.KEYWORD: "narration contains",
        }[self.match_on]
        return f"{label} {self.normalized_pattern} -> {self.category}"


@dataclass(frozen=True)
class RuleHit:
    """A decision made by the rule layers, before the model is consulted."""

    category: str
    source: str
    confidence: float
    reason: str

    @property
    def is_hit(self) -> bool:
        return bool(self.category)


NO_HIT = RuleHit(category="", source="", confidence=0.0, reason="")


class _Unset:
    """Sentinel distinguishing "not supplied" from a supplied ``None``.

    Without it, passing ``merchant_category=None`` to say "this merchant is not
    in the dictionary" is indistinguishable from omitting the argument, and the
    field is silently re-derived from the narration - so the caller's explicit
    statement is ignored.
    """

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "UNSET"


UNSET = _Unset()


class RuleEngine:
    """Layers 1 and 2, in precedence order."""

    def __init__(self, user_rules: list[UserRule] | None = None):
        self.user_rules: list[UserRule] = list(user_rules or [])
        self._merchants = load_merchants()
        self._categories = load_categories()

    # -- rule management ---------------------------------------------------

    def add_rule(self, rule: UserRule) -> None:
        """Add a rule, replacing any earlier rule with the same target.

        A correction must supersede the previous one rather than queue behind
        it, or the first rule the user ever made would win forever.
        """
        self.user_rules = [
            existing
            for existing in self.user_rules
            if not (
                existing.match_on is rule.match_on
                and existing.normalized_pattern == rule.normalized_pattern
            )
        ]
        self.user_rules.append(rule)

    def rule_from_correction(
        self,
        *,
        category: str,
        merchant: str = "",
        upi_handle: str = "",
    ) -> UserRule | None:
        """Turn a user's category correction into a reusable rule.

        Prefers the UPI handle: the same shop prints its name several ways, but
        the handle is stable. Peer transfers and ATM withdrawals produce no rule
        - "PERSON" or "ATM WITHDRAWAL" would capture every such transaction.
        """
        merchant = str(merchant or "").strip().upper()
        upi_handle = str(upi_handle or "").strip().lower()

        if upi_handle:
            return UserRule(MatchOn.UPI_HANDLE, upi_handle, category)
        if merchant and merchant not in {"PERSON", "ATM WITHDRAWAL", ""}:
            return UserRule(MatchOn.MERCHANT, merchant, category)
        return None

    # -- classification ----------------------------------------------------

    def classify(
        self,
        narration: object,
        *,
        merchant: str | _Unset | None = UNSET,
        upi_handle: str | _Unset | None = UNSET,
        direction: str | None = None,
        merchant_category: str | _Unset | None = UNSET,
        is_person: bool | _Unset | None = UNSET,
    ) -> RuleHit:
        """Apply the rule layers to one transaction.

        Fields left as :data:`UNSET` are derived from the narration. Passing
        ``None`` explicitly means "this field has no value", which for
        ``merchant_category`` is how a caller says the merchant is not in the
        dictionary.

        Returns :data:`NO_HIT` when the transaction needs the model.
        """
        text = str(narration or "")

        if (
            isinstance(merchant, _Unset)
            or isinstance(upi_handle, _Unset)
            or isinstance(merchant_category, _Unset)
            or isinstance(is_person, _Unset)
        ):
            features = parse_narration(text)
            if isinstance(merchant, _Unset):
                merchant = features.merchant
            if isinstance(upi_handle, _Unset):
                upi_handle = features.upi_handle
            if isinstance(merchant_category, _Unset):
                merchant_category = features.merchant_category
            if isinstance(is_person, _Unset):
                is_person = features.is_person

        merchant = str(merchant or "")
        upi_handle = str(upi_handle or "")

        # --- Layer 1: user rules, which always win -------------------------
        for rule in reversed(self.user_rules):
            if rule.matches(merchant=merchant, upi_handle=upi_handle, narration=text):
                return RuleHit(
                    category=rule.category,
                    source=SOURCE_RULE,
                    confidence=1.0,
                    reason=f"Your rule: {rule.describe()}",
                )

        # --- Layer 2a: the merchant dictionary ----------------------------
        if merchant_category:
            # A credit from a merchant is a refund, not a purchase: a ₹2,000
            # credit from Amazon is income, not shopping.
            if direction == CREDIT and self._categories.kind_of(merchant_category) == "EXPENSE":
                return RuleHit(
                    category="Income",
                    source=SOURCE_MERCHANT,
                    confidence=0.90,
                    reason=f"Credit from {merchant}, so a refund or cashback",
                )
            return RuleHit(
                category=merchant_category,
                source=SOURCE_MERCHANT,
                confidence=0.97,
                reason=f"{merchant} is a known merchant",
            )

        # --- Layer 2b: narration keyword rules ----------------------------
        for keyword_rule in self._merchants.keyword_rules:
            matched = keyword_rule.regex.search(text)
            if not matched:
                continue
            token = matched.group(0).strip() or keyword_rule.pattern

            # A keyword says what the money was *for*; it does not say who it
            # went to. "Rent share" sent to meera977@oksbi is splitting rent
            # with a flatmate - a transfer between individuals, not a rent
            # payment. Letting the keyword win inflated Rent & housing and hid
            # the transfers, which matters because transfers are deliberately
            # not counted as consumption.
            #
            # This was found by hand-labelled data: nine of ten mistakes on the
            # first real evaluation were this single pattern. It is narrowed to
            # expense keywords on purpose - the person signal is only "consumer
            # PSP handle and nothing says business", which is too weak to route
            # every payment on, but strong enough to stop a keyword overriding
            # it. Someone whose landlord is an individual wants the other
            # answer, and the user-rule layer above already provides it.
            if (
                bool(is_person)
                and self._categories.kind_of(keyword_rule.category) == "EXPENSE"
            ):
                return RuleHit(
                    category="Transfers (people)",
                    source=SOURCE_KEYWORD,
                    confidence=0.85,
                    reason=(
                        f'{"Received from" if direction == CREDIT else "Sent to"} '
                        f'{merchant or upi_handle or "an individual"}, who looks like a '
                        f'person, so "{token}" describes what it was for rather than a '
                        "payment to a business"
                    ),
                )

            return RuleHit(
                category=keyword_rule.category,
                source=SOURCE_KEYWORD,
                confidence=0.88,
                reason=f'Narration contains "{token}"',
            )

        # --- A credit with no other explanation is income -----------------
        if direction == CREDIT:
            return RuleHit(
                category="Income",
                source=SOURCE_KEYWORD,
                confidence=0.70,
                reason="Money received with no matching merchant",
            )

        return NO_HIT

    def classify_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the rule layers to a transactions frame.

        Adds ``category``, ``category_source``, ``confidence`` and ``reason``;
        rows the rules cannot decide are left null for the model.
        """
        from fincat.features.narration import add_features

        work = df.copy()
        if "merchant" not in work.columns:
            work = add_features(work)
        if "merchant_category" not in work.columns:
            work["merchant_category"] = None

        hits = [
            self.classify(
                row.narration,
                merchant=getattr(row, "merchant", ""),
                upi_handle=getattr(row, "upi_handle", ""),
                direction=getattr(row, "direction", None),
                # The column is authoritative here: add_features already filled
                # it in, so a null means "not a known merchant", not "unknown".
                merchant_category=_clean_category(getattr(row, "merchant_category", None)),
                is_person=bool(getattr(row, "is_person", False) or False),
            )
            for row in work.itertuples(index=False)
        ]

        work["category"] = [h.category or None for h in hits]
        work["category_source"] = [h.source or None for h in hits]
        work["confidence"] = [h.confidence if h.is_hit else None for h in hits]
        work["reason"] = [h.reason or None for h in hits]
        return work


def _clean_category(value: object) -> str | None:
    """Normalize a merchant-category cell to a string or None.

    pandas stores a missing value as NaN rather than None, and NaN is truthy, so
    without this every row would look like a dictionary hit on the category
    "nan".
    """
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


#: Characters that make a keyword rule a regex rather than a literal.
_REGEX_CHARS = re.compile(r"[\\^$.|?*+()\[\]{}]")


def looks_like_regex(pattern: str) -> bool:
    """Whether a user-entered pattern contains regex metacharacters.

    User rules match literally, so the UI can warn before someone types a
    pattern expecting it to behave like a regular expression.
    """
    return bool(_REGEX_CHARS.search(pattern))


__all__ = [
    "NO_HIT",
    "MatchOn",
    "RuleEngine",
    "RuleHit",
    "UserRule",
    "looks_like_regex",
]
