"""The layered categorizer: rules, dictionary, then the model.

This is what the app calls. The layering is described in :mod:`.rules`; what
this module adds is the model fallback and the review flag.

Every row ends up with four things, and all four are needed:

* ``category`` - the decision
* ``category_source`` - which layer decided, so a user can see why
* ``confidence`` - how sure, which drives the review queue
* ``reason`` - a sentence a person can read, because an unexplained category is
  one the user cannot trust or correct
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from fincat.categorize.dataset import build_text_feature
from fincat.categorize.models import CategoryModel, load_default_model
from fincat.categorize.rules import UNSET, RuleEngine, UserRule, _clean_category, _Unset
from fincat.config import load_categories, load_settings
from fincat.features.narration import add_features
from fincat.schema import SOURCE_FALLBACK, SOURCE_MODEL, SOURCE_USER


@dataclass
class CategoryDecision:
    """The final decision for one transaction."""

    category: str
    source: str
    confidence: float
    reason: str
    needs_review: bool = False
    alternatives: tuple[tuple[str, float], ...] = ()


class Categorizer:
    """The full three-layer categorizer."""

    def __init__(
        self,
        *,
        model: CategoryModel | None = None,
        user_rules: list[UserRule] | None = None,
        confidence_threshold: float | None = None,
    ):
        self.rules = RuleEngine(user_rules)
        self.model = model
        settings = load_settings()
        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else float(settings.get("categorizer.confidence_threshold", 0.70))
        )
        self.fallback = load_categories().fallback

    @classmethod
    def load(cls, *, user_rules: list[UserRule] | None = None) -> Categorizer:
        """Build a categorizer using the trained model, if one exists.

        Works without a model: the rule layers alone handle known merchants, so
        the app is usable before anything is trained.
        """
        return cls(model=load_default_model(), user_rules=user_rules)

    @property
    def has_model(self) -> bool:
        return self.model is not None

    # -- single transaction -------------------------------------------------

    def categorize(
        self,
        narration: object,
        *,
        amount: object = None,
        direction: str | None = None,
        merchant: str | None = UNSET,  # type: ignore[assignment]
        upi_handle: str | None = UNSET,  # type: ignore[assignment]
        is_person: bool | None = None,
        merchant_category: str | None = UNSET,  # type: ignore[assignment]
    ) -> CategoryDecision:
        """Categorize one transaction.

        Fields left unset are derived from the narration; passing ``None`` says
        the field genuinely has no value.
        """
        hit = self.rules.classify(
            narration,
            merchant=merchant,
            upi_handle=upi_handle,
            direction=direction,
            merchant_category=merchant_category,
            is_person=UNSET if is_person is None else is_person,
        )
        if hit.is_hit:
            return CategoryDecision(
                category=hit.category,
                source=hit.source,
                confidence=hit.confidence,
                reason=hit.reason,
                needs_review=False,
            )

        if self.model is None:
            return CategoryDecision(
                category=self.fallback,
                source=SOURCE_FALLBACK,
                confidence=0.0,
                reason="No matching rule and no trained model yet",
                needs_review=True,
            )

        text = build_text_feature(
            narration,
            mode=None,
            merchant=None if isinstance(merchant, _Unset) else merchant,
            amount=amount,
            is_person=is_person,
        )
        prediction = self.model.predict([text])[0]
        needs_review = prediction.confidence < self.confidence_threshold

        reason = f"Predicted from the narration ({prediction.confidence:.0%} confident)"
        if needs_review:
            reason += " - below the review threshold, so please check it"

        return CategoryDecision(
            category=prediction.category,
            source=SOURCE_MODEL,
            confidence=prediction.confidence,
            reason=reason,
            needs_review=needs_review,
            alternatives=tuple(prediction.alternatives),
        )

    # -- whole frame --------------------------------------------------------

    def categorize_frame(
        self,
        df: pd.DataFrame,
        *,
        respect_user_categories: bool = True,
    ) -> pd.DataFrame:
        """Categorize a transactions frame.

        Rows already marked ``category_source == USER`` are left alone: a
        correction the person made must survive re-running the categorizer, or
        the feedback loop silently undoes itself.
        """
        if df.empty:
            out = df.copy()
            for column in ("category", "category_source", "confidence", "reason", "needs_review"):
                if column not in out.columns:
                    out[column] = pd.Series(dtype="object")
            return out

        work = df.copy()
        if "merchant" not in work.columns or "mode" not in work.columns:
            work = add_features(work)
        if "merchant_category" not in work.columns:
            work["merchant_category"] = None

        keep = (
            work["category_source"].eq(SOURCE_USER).fillna(False)
            if respect_user_categories and "category_source" in work.columns
            else pd.Series(False, index=work.index)
        )

        decisions: list[CategoryDecision | None] = []
        for position, row in enumerate(work.itertuples(index=False)):
            if bool(keep.iloc[position]):
                decisions.append(None)
                continue
            decisions.append(
                self.categorize(
                    row.narration,
                    amount=getattr(row, "amount", None),
                    direction=getattr(row, "direction", None),
                    merchant=getattr(row, "merchant", None),
                    upi_handle=getattr(row, "upi_handle", None),
                    is_person=getattr(row, "is_person", None),
                    merchant_category=_clean_category(
                        getattr(row, "merchant_category", None)
                    ),
                )
            )

        def pick(column: str, attribute: str, default: object):
            existing = work[column] if column in work.columns else pd.Series(default, index=work.index)
            return [
                existing.iloc[i] if decision is None else getattr(decision, attribute)
                for i, decision in enumerate(decisions)
            ]

        work["category"] = pick("category", "category", self.fallback)
        work["category_source"] = pick("category_source", "source", SOURCE_FALLBACK)
        work["confidence"] = pick("confidence", "confidence", 0.0)
        work["reason"] = pick("reason", "reason", "")
        work["needs_review"] = [
            False if decision is None else decision.needs_review for decision in decisions
        ]
        return work

    # -- feedback loop -------------------------------------------------------

    def apply_correction(
        self,
        *,
        category: str,
        merchant: str = "",
        upi_handle: str = "",
    ) -> UserRule | None:
        """Record a user's correction as a rule, so it applies immediately.

        Retraining happens later and in bulk; the rule is what makes the fix
        visible on the next row rather than after the next training run.
        """
        rule = self.rules.rule_from_correction(
            category=category, merchant=merchant, upi_handle=upi_handle
        )
        if rule is not None:
            self.rules.add_rule(rule)
        return rule

    def review_queue(self, df: pd.DataFrame, *, limit: int = 50) -> pd.DataFrame:
        """Lowest-confidence transactions first.

        This ordering is the active-learning part: correcting the row the model
        is least sure about teaches it more than correcting one it already has
        right, so the person's time buys the most accuracy.
        """
        if df.empty or "confidence" not in df.columns:
            return df.head(0)
        pending = df[df["category_source"].ne(SOURCE_USER).fillna(True)]
        pending = pending[pd.to_numeric(pending["confidence"], errors="coerce").notna()]
        return pending.nsmallest(limit, "confidence")


def categorize_transactions(
    df: pd.DataFrame,
    *,
    user_rules: list[UserRule] | None = None,
) -> pd.DataFrame:
    """Convenience wrapper: load the categorizer and run it over a frame."""
    return Categorizer.load(user_rules=user_rules).categorize_frame(df)


__all__ = [
    "CategoryDecision",
    "Categorizer",
    "categorize_transactions",
]
