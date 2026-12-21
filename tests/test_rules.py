"""The rule layers: user rules, the merchant dictionary and keyword rules.

Layer order is the thing these tests protect. A user rule that loses to a
prediction is a bug the user experiences as the app ignoring them.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fincat.categorize.rules import (
    MatchOn,
    RuleEngine,
    UserRule,
    looks_like_regex,
)
from fincat.schema import (
    CREDIT,
    DEBIT,
    SOURCE_KEYWORD,
    SOURCE_MERCHANT,
    SOURCE_RULE,
)


class TestUserRule:
    def test_merchant_rule_matches_exactly(self):
        rule = UserRule(MatchOn.MERCHANT, "SWIGGY", "Food & dining")
        assert rule.matches(merchant="SWIGGY", upi_handle="", narration="")
        assert not rule.matches(merchant="ZOMATO", upi_handle="", narration="")

    def test_merchant_rule_ignores_case(self):
        rule = UserRule(MatchOn.MERCHANT, "swiggy", "Food & dining")
        assert rule.matches(merchant="SWIGGY", upi_handle="", narration="")

    def test_handle_rule(self):
        rule = UserRule(MatchOn.UPI_HANDLE, "rahul@okaxis", "Rent & housing")
        assert rule.matches(merchant="", upi_handle="rahul@okaxis", narration="")
        assert not rule.matches(merchant="", upi_handle="priya@okaxis", narration="")

    def test_keyword_rule_matches_a_substring(self):
        rule = UserRule(MatchOn.KEYWORD, "GYM", "Health")
        assert rule.matches(merchant="", upi_handle="", narration="UPI-FITNESS GYM-gym@ybl")

    def test_rejects_an_unknown_category(self):
        with pytest.raises(ValueError, match="Unknown category"):
            UserRule(MatchOn.MERCHANT, "SWIGGY", "Not A Category")

    def test_rejects_an_empty_pattern(self):
        with pytest.raises(ValueError, match="non-empty pattern"):
            UserRule(MatchOn.MERCHANT, "   ", "Food & dining")

    def test_parses_a_match_type_from_text(self):
        assert MatchOn.parse("merchant") is MatchOn.MERCHANT
        assert MatchOn.parse("UPI_HANDLE") is MatchOn.UPI_HANDLE

    def test_rejects_an_unknown_match_type(self):
        with pytest.raises(ValueError, match="Unknown rule type"):
            MatchOn.parse("COLOUR")

    def test_describes_itself_readably(self):
        rule = UserRule(MatchOn.UPI_HANDLE, "rahul@okaxis", "Rent & housing")
        assert rule.describe() == "UPI handle is RAHUL@OKAXIS -> Rent & housing"


class TestLayerOrder:
    """The whole point of the design: a user rule always wins."""

    def test_a_user_rule_overrides_the_merchant_dictionary(self):
        engine = RuleEngine([UserRule(MatchOn.MERCHANT, "SWIGGY", "Transfers (people)")])
        hit = engine.classify(
            "UPI-SWIGGY-swiggy.food@ybl-412345",
            merchant="SWIGGY",
            upi_handle="swiggy.food@ybl",
            merchant_category="Food & dining",
            direction=DEBIT,
        )
        assert hit.category == "Transfers (people)"
        assert hit.source == SOURCE_RULE
        assert hit.confidence == 1.0

    def test_a_user_rule_overrides_a_keyword_rule(self):
        engine = RuleEngine([UserRule(MatchOn.KEYWORD, "ATW", "Shopping")])
        hit = engine.classify("ATW-512345XXXXXX1234-MUMBAI", merchant="", upi_handle="", merchant_category=None)
        assert hit.category == "Shopping"
        assert hit.source == SOURCE_RULE

    def test_the_dictionary_beats_keyword_rules(self):
        engine = RuleEngine()
        hit = engine.classify(
            "UPI-JIO RECHARGE-jio@ybl-412345",
            merchant="JIO",
            upi_handle="jio@ybl",
            merchant_category="Bills & utilities",
            direction=DEBIT,
        )
        assert hit.source == SOURCE_MERCHANT

    def test_a_keyword_rule_applies_when_no_merchant_matched(self):
        engine = RuleEngine()
        hit = engine.classify(
            "ACH D- TP ACH ICICIBANK-LOAN123 EMI",
            merchant="UNKNOWN LENDER",
            upi_handle="",
            merchant_category=None,
            direction=DEBIT,
        )
        assert hit.category == "EMI & loans"
        assert hit.source == SOURCE_KEYWORD

    def test_an_unknown_debit_falls_through_to_the_model(self):
        engine = RuleEngine()
        hit = engine.classify(
            "UPI/412345/SHREE GANESH PROVISION/stores@ybl/Pay",
            merchant="SHREE GANESH PROVISION",
            upi_handle="stores@ybl",
            merchant_category=None,
            direction=DEBIT,
        )
        assert not hit.is_hit, "unknown merchants must reach the model"

    def test_an_explicit_none_category_is_respected(self):
        """Passing merchant_category=None states that the merchant is not in
        the dictionary. It must not be confused with omitting the argument,
        which re-derives the field from the narration."""
        engine = RuleEngine()
        hit = engine.classify(
            "ATW-512345XXXXXX1234-S1ANMU12-MUMBAI",
            merchant="UNKNOWN SHOP",
            upi_handle="",
            merchant_category=None,
            direction=DEBIT,
        )
        assert hit.category == "Cash"
        assert hit.source == SOURCE_KEYWORD

    def test_an_omitted_field_is_derived_from_the_narration(self):
        engine = RuleEngine()
        hit = engine.classify("ATW-512345XXXXXX1234-S1ANMU12-MUMBAI", direction=DEBIT)
        assert hit.category == "Cash"
        assert hit.source == SOURCE_MERCHANT

    def test_the_newest_rule_wins(self):
        """A second correction must supersede the first, not queue behind it."""
        engine = RuleEngine()
        engine.add_rule(UserRule(MatchOn.MERCHANT, "DMART", "Shopping"))
        engine.add_rule(UserRule(MatchOn.MERCHANT, "DMART", "Groceries"))
        hit = engine.classify("POS DMART", merchant="DMART", upi_handle="", merchant_category=None)
        assert hit.category == "Groceries"

    def test_a_replacement_rule_does_not_accumulate(self):
        engine = RuleEngine()
        engine.add_rule(UserRule(MatchOn.MERCHANT, "DMART", "Shopping"))
        engine.add_rule(UserRule(MatchOn.MERCHANT, "DMART", "Groceries"))
        assert len(engine.user_rules) == 1


class TestRefundHandling:
    def test_a_credit_from_an_expense_merchant_is_income(self):
        """A 2,000 rupee credit from Amazon is a refund, not shopping."""
        engine = RuleEngine()
        hit = engine.classify(
            "UPI-AMAZON-amazonpay@apl-412345",
            merchant="AMAZON",
            upi_handle="amazonpay@apl",
            merchant_category="Shopping",
            direction=CREDIT,
        )
        assert hit.category == "Income"
        assert "refund" in hit.reason.lower()

    def test_a_debit_to_the_same_merchant_is_still_shopping(self):
        engine = RuleEngine()
        hit = engine.classify(
            "UPI-AMAZON-amazonpay@apl-412345",
            merchant="AMAZON",
            upi_handle="amazonpay@apl",
            merchant_category="Shopping",
            direction=DEBIT,
        )
        assert hit.category == "Shopping"

    def test_a_credit_from_an_income_merchant_stays_income(self):
        engine = RuleEngine()
        hit = engine.classify(
            "NEFT-SBIN0001234-SALARY",
            merchant="SALARY",
            upi_handle="",
            merchant_category="Income",
            direction=CREDIT,
        )
        assert hit.category == "Income"
        assert hit.source == SOURCE_MERCHANT

    def test_an_unexplained_credit_is_income(self):
        engine = RuleEngine()
        hit = engine.classify(
            "SOME UNRECOGNISED CREDIT",
            merchant="UNKNOWN",
            upi_handle="",
            merchant_category=None,
            direction=CREDIT,
        )
        assert hit.category == "Income"

    def test_an_investment_credit_is_not_called_a_refund(self):
        """Investments are a TRANSFER, not an expense, so a redemption credit
        must not be rewritten as income."""
        engine = RuleEngine()
        hit = engine.classify(
            "UPI-ZERODHA-zerodha@ybl-412345",
            merchant="ZERODHA",
            upi_handle="zerodha@ybl",
            merchant_category="Investments",
            direction=CREDIT,
        )
        assert hit.category == "Investments"


class TestCorrectionsBecomeRules:
    def test_prefers_the_upi_handle(self):
        """The handle is stable; the printed name varies."""
        engine = RuleEngine()
        rule = engine.rule_from_correction(
            category="Groceries", merchant="BLINKIT", upi_handle="blinkit@ybl"
        )
        assert rule is not None
        assert rule.match_on is MatchOn.UPI_HANDLE
        assert rule.pattern == "blinkit@ybl"

    def test_falls_back_to_the_merchant(self):
        engine = RuleEngine()
        rule = engine.rule_from_correction(category="Shopping", merchant="CROMA")
        assert rule is not None
        assert rule.match_on is MatchOn.MERCHANT

    @pytest.mark.parametrize("merchant", ["PERSON", "ATM WITHDRAWAL", ""])
    def test_no_rule_for_a_generic_merchant(self, merchant):
        """A rule on PERSON would capture every peer transfer the user makes."""
        engine = RuleEngine()
        assert engine.rule_from_correction(category="Health", merchant=merchant) is None


class TestClassifyFrame:
    def test_adds_the_decision_columns(self, sample_rows):
        out = RuleEngine().classify_frame(sample_rows)
        for column in ("category", "category_source", "confidence", "reason"):
            assert column in out.columns

    def test_known_merchants_are_decided_by_the_dictionary(self, sample_rows):
        out = RuleEngine().classify_frame(sample_rows)
        assert (out["category_source"] == SOURCE_MERCHANT).all()

    def test_every_decision_carries_a_readable_reason(self, sample_rows):
        out = RuleEngine().classify_frame(sample_rows)
        assert out["reason"].notna().all()
        assert out["reason"].str.len().min() > 10

    def test_unknown_rows_are_left_for_the_model(self):
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-12-01"]),
                "narration": ["UPI/412345/SHREE GANESH PROVISION/stores@ybl/Pay"],
                "amount": [340.0],
                "direction": [DEBIT],
            }
        )
        out = RuleEngine().classify_frame(df)
        assert out["category"].isna().all()

    def test_empty_frame(self):
        out = RuleEngine().classify_frame(pd.DataFrame({"narration": []}))
        assert out.empty


def test_looks_like_regex():
    assert looks_like_regex("SWIGGY.*")
    assert looks_like_regex("(FOOD|DRINK)")
    assert not looks_like_regex("SWIGGY INSTAMART")


class TestPersonBeatsAnExpenseKeyword:
    """Found by hand-labelling, not by inspection.

    Nine of ten mistakes on the first real evaluation were one pattern: money
    sent to an individual with "Rent share" in the note, categorized as
    Rent & housing by a keyword rule. A keyword says what the money was *for*;
    it does not say who it went to. This matters beyond neatness - transfers
    are deliberately not counted as consumption, so the bug both inflated rent
    and hid the transfers.
    """

    @pytest.fixture
    def engine(self) -> RuleEngine:
        return RuleEngine()

    @pytest.mark.parametrize(
        "narration",
        [
            "UPI-MEERA NAIR-meera3068@okhdfcbank-AXIS0000001-3084606426-Rent share",
            "UPI/DR/149968771725/MEERA NAIR/SBIN/meera977@oksbi/Rent share",
            "UPI-ROHAN JOSHI-rohan9665@apl-AXIS0000001-576731596691-Rent",
        ],
    )
    def test_rent_sent_to_a_person_is_a_transfer(self, engine, narration):
        hit = engine.classify(narration, direction=DEBIT, is_person=True)
        assert hit.category == "Transfers (people)"

    def test_the_reason_explains_itself(self, engine):
        hit = engine.classify(
            "UPI-MEERA NAIR-meera977@oksbi-Rent share", direction=DEBIT, is_person=True
        )
        # An alert the user cannot check is one they learn to ignore.
        assert "person" in hit.reason.lower()

    def test_rent_to_a_business_is_still_rent(self, engine):
        hit = engine.classify(
            "UPI-NOBROKER-nobroker.pay@icici-Rent", direction=DEBIT, is_person=False
        )
        assert hit.category == "Rent & housing"

    def test_a_user_rule_still_wins(self):
        # Someone whose landlord is an individual wants the other answer, and
        # this is the layer that provides it.
        engine = RuleEngine(
            user_rules=[UserRule(MatchOn.KEYWORD, "MEERA", "Rent & housing")]
        )
        hit = engine.classify(
            "UPI-MEERA NAIR-meera977@oksbi-Rent share", direction=DEBIT, is_person=True
        )
        assert hit.category == "Rent & housing"
        assert hit.source == SOURCE_RULE

    def test_a_credit_from_a_person_is_not_forced_to_transfers(self, engine):
        # Money arriving is handled by the credit rules below the keyword layer;
        # the person guard applies to money going out.
        hit = engine.classify(
            "UPI-MEERA NAIR-meera977@oksbi-Rent share", direction=CREDIT, is_person=True
        )
        assert hit.category != "Rent & housing"

    def test_a_non_expense_keyword_is_not_overridden(self, engine):
        # Only expense keywords are overridden: an investment or a transfer
        # keyword is already describing where the money went, not what for.
        hit = engine.classify("UPI-ZERODHA-zerodha@hdfcbank", direction=DEBIT, is_person=False)
        assert hit.category == "Investments"
