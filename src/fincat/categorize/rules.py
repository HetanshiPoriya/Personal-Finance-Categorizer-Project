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
        merchant: str | None = None,
        upi_handle: str | None = None,
        direction: str | None = None,
        merchant_category: str | None = None,
    ) -> RuleHit:
        """Apply the rule layers to one transaction.

        Returns :data:`NO_HIT` when the transaction needs the model.
        """
        text = str(narration or "")

        if merchant is None or upi_handle is None or merchant_category is None:
            features = parse_narration(text)
            merchant = merchant if merchant is not None else features.merchant
            upi_handle = upi_handle if upi_handle is not None else features.upi_handle
            merchant_category = (
                merchant_category
                if merchant_category is not None
                else features.merchant_category
            )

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
            if keyword_rule.regex.search(text):
                matched = keyword_rule.regex.search(text)
                token = matched.group(0).strip() if matched else keyword_rule.pattern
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
                merchant_category=getattr(row, "merchant_category", None),
            )
            for row in work.itertuples(index=False)
        ]

        work["category"] = [h.category or None for h in hits]
        work["category_source"] = [h.source or None for h in hits]
        work["confidence"] = [h.confidence if h.is_hit else None for h in hits]
        work["reason"] = [h.reason or None for h in hits]
        return work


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
