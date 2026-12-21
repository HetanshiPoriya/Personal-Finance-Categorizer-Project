"""Narration parsing, tested against the formats real banks print.

The narration is the only description a bank gives, so what this module
extracts sets the ceiling on categorization accuracy. The cases below cover
every rail and every bank layout the parsers support.
"""

from __future__ import annotations

import pytest

from fincat.features.merchant_normalizer import (
    clean_merchant,
    normalize_merchant,
)
from fincat.features.narration import (
    add_features,
    amount_bucket,
    detect_mode,
    extract_merchant_candidate,
    extract_upi_handle,
    handle_is_person,
    parse_narration,
)


class TestDetectMode:
    @pytest.mark.parametrize(
        ("narration", "mode"),
        [
            ("UPI/DR/412345678901/SWIGGY/YESB/swiggy.food@ybl/Pay", "UPI"),
            ("UPI-ZOMATO LTD-zomato@hdfcbank-HDFC0000001-412345", "UPI"),
            ("TO TRANSFER-UPI/DR/412345/BLINKIT/HDFC/blinkit@ybl/Pay", "UPI"),
            ("UPI/P2M/412345678901/MYNTRA", "UPI"),
            ("POS 4321XXXXXX1234 DMART AVENUE SUPERMARKETS MUMBAI", "POS"),
            ("VIN/CROMA/MUMBAI/412345", "POS"),
            ("NEFT-SBIN0001234-RAHUL SHARMA-SALARY", "NEFT"),
            ("NEFT DR-UTIB0001234-ACME CORP-998877", "NEFT"),
            ("IMPS-412345678901-PRIYA MENON-YESB-Transfer", "IMPS"),
            ("RTGS-HDFCR52026121400012345-PROPERTY PAYMENT", "RTGS"),
            ("ATW-512345XXXXXX1234-S1ANMU12-MUMBAI", "ATM"),
            ("ATM WDL-ATM CASH 4321XXXXXX1234 PUNE", "ATM"),
            ("NWD-4321XXXXXX1234-BENGALURU", "ATM"),
            ("ACH D- TP ACH ICICIBANK-LOAN123", "ACH"),
            ("NACH/BAJAJ FINANCE/412345", "ACH"),
            ("CHQ PAID-MICR CTS-123456", "CHEQUE"),
            ("CREDIT INTEREST CAPITALISED", "INTEREST"),
            ("AMB CHRG INCL GST FOR NOV2026", "CHARGES"),
        ],
    )
    def test_identifies_the_rail(self, narration, mode):
        assert detect_mode(narration) == mode

    def test_a_bare_domain_is_a_card_payment(self):
        """NETFLIX.COM carries no rail word but is always a card charge."""
        assert detect_mode("NETFLIX.COM") == "CARD"
        assert detect_mode("AMAZON.IN") == "CARD"

    def test_unknown_narration(self):
        assert detect_mode("SOMETHING UNRECOGNISABLE") == "OTHER"

    def test_blank_narration(self):
        assert detect_mode("") == "OTHER"
        assert detect_mode(None) == "OTHER"

    def test_atm_wins_over_card(self):
        """An ATM narration mentions the card number; it is still a withdrawal."""
        assert detect_mode("ATW-512345XXXXXX1234 DEBIT CARD MUMBAI") == "ATM"


class TestUpiHandle:
    @pytest.mark.parametrize(
        ("narration", "handle"),
        [
            ("UPI/DR/412345678901/SWIGGY/YESB/swiggy.food@ybl/Pay", "swiggy.food@ybl"),
            ("UPI-ZOMATO LTD-zomato@hdfcbank-HDFC0000001-412345", "zomato@hdfcbank"),
            ("UPI/412345/Pay/UBER/ICIC/uber.pay@icici", "uber.pay@icici"),
            ("UPI-9876543210@ybl-RAHUL SHARMA", "9876543210@ybl"),
            ("UPI/P2A/412345/rahul.sharma1992@oksbi", "rahul.sharma1992@oksbi"),
        ],
    )
    def test_extracts_the_handle(self, narration, handle):
        assert extract_upi_handle(narration) == handle

    def test_lower_cases_the_handle(self):
        assert extract_upi_handle("UPI/SWIGGY/SWIGGY.FOOD@YBL") == "swiggy.food@ybl"

    def test_returns_blank_when_absent(self):
        assert extract_upi_handle("POS 4321XXXX DMART MUMBAI") == ""
        assert extract_upi_handle("") == ""

    def test_ignores_an_ifsc_that_follows(self):
        handle = extract_upi_handle("UPI-SWIGGY-swiggy@ybl-HDFC0000001-412345")
        assert handle == "swiggy@ybl"


class TestPersonDetection:
    @pytest.mark.parametrize(
        "handle",
        ["9876543210@ybl", "+919876543210@paytm", "8123456789@oksbi"],
    )
    def test_phone_number_handles_are_people(self, handle):
        assert handle_is_person(handle)

    @pytest.mark.parametrize(
        "handle",
        ["rahul.sharma1992@oksbi", "priya2024@okaxis", "amitpatel@ybl"],
    )
    def test_personal_names_on_consumer_psps_are_people(self, handle):
        assert handle_is_person(handle)

    @pytest.mark.parametrize(
        "handle",
        [
            "swiggy.food@ybl",
            "zomato@hdfcbank",
            "blinkit@ybl",
            "uber.pay@icici",
            "amazonpay@apl",
        ],
    )
    def test_known_merchants_are_not_people(self, handle):
        """A brand on a consumer PSP suffix is still a business."""
        assert not handle_is_person(handle)

    def test_business_words_mark_a_business(self):
        assert not handle_is_person("somethingstore@ybl")
        assert not handle_is_person("newshop.bills@paytm")

    def test_blank_handle(self):
        assert not handle_is_person("")
        assert not handle_is_person("notahandle")


class TestCleanMerchant:
    @pytest.mark.parametrize(
        ("raw", "cleaned"),
        [
            ("SWIGGY LIMITED", "SWIGGY"),
            ("BUNDL TECHNOLOGIES PRIVATE LIMITED", "BUNDL"),
            ("ZOMATO LTD", "ZOMATO"),
            ("AVENUE SUPERMARTS LTD", "AVENUE SUPERMARTS"),
            ("UBER INDIA SYSTEMS PVT LTD", "UBER SYSTEMS"),
            ("  MYNTRA   DESIGNS  ", "MYNTRA DESIGNS"),
        ],
    )
    def test_strips_legal_suffixes(self, raw, cleaned):
        assert clean_merchant(raw) == cleaned

    def test_strips_masked_card_numbers(self):
        assert clean_merchant("4321XXXXXX1234 DMART") == "DMART"

    def test_strips_long_reference_numbers(self):
        assert clean_merchant("SWIGGY 412345678901") == "SWIGGY"

    def test_strips_mixed_reference_codes(self):
        assert clean_merchant("S1ANMU12345 MUMBAI ATM") == "MUMBAI"

    def test_strips_trailing_city_names(self):
        assert clean_merchant("CROMA MUMBAI") == "CROMA"
        assert clean_merchant("DECATHLON SPORTS BENGALURU") == "DECATHLON SPORTS"

    def test_keeps_a_city_that_is_part_of_the_name(self):
        """A city only counts as noise at the end of the string."""
        assert "BANGALORE" in clean_merchant("BANGALORE METRO RAIL CORPORATION")

    def test_keeps_short_digits_in_brand_names(self):
        """1MG, ZEE5 and BOX8 are real names, not reference numbers."""
        assert clean_merchant("TATA 1MG") == "TATA 1MG"
        assert clean_merchant("ZEE5") == "ZEE5"
        assert clean_merchant("BOX8") == "BOX8"

    def test_strips_rail_words(self):
        assert clean_merchant("UPI DR SWIGGY PAYMENT") == "SWIGGY"

    def test_handles_blank_input(self):
        assert clean_merchant("") == ""
        assert clean_merchant(None) == ""


class TestNormalizeMerchant:
    def test_exact_alias_match(self):
        match = normalize_merchant("BUNDL TECHNOLOGIES")
        assert match.name == "SWIGGY"
        assert match.category == "Food & dining"
        assert match.how == "exact"

    def test_a_listed_misspelling_matches_exactly(self):
        """SWIGY is listed as an alias, so it never needs the fuzzy stage."""
        match = normalize_merchant("SWIGY")
        assert match.name == "SWIGGY"
        assert match.how == "exact"

    def test_fuzzy_match_catches_an_unlisted_typo(self):
        """An unlisted misspelling still resolves, because it shares most of
        its characters with a listed alias."""
        match = normalize_merchant("SWIGGYY")
        assert match.name == "SWIGGY"
        assert match.how == "fuzzy"

    def test_fuzzy_match_handles_extra_words(self):
        match = normalize_merchant("SWIGGY INSTAMART")
        assert match.name == "SWIGGY"

    def test_handle_identifies_a_mangled_merchant(self):
        """When the merchant text is unusable, the UPI handle still names it."""
        match = normalize_merchant("XYZ123", upi_handle="zomato@hdfcbank")
        assert match.name == "ZOMATO"
        assert match.how == "handle"

    def test_unknown_merchant_is_returned_cleaned(self):
        match = normalize_merchant("SHREE GANESH PROVISION")
        assert not match.is_known
        assert match.name == "SHREE GANESH PROVISION"
        assert match.category is None

    def test_a_high_threshold_rejects_a_weak_match(self):
        assert not normalize_merchant("SWIGGYY", threshold=100).is_known

    def test_blank_input(self):
        match = normalize_merchant("")
        assert match.name == ""
        assert not match.is_known


class TestMerchantCandidate:
    @pytest.mark.parametrize(
        ("narration", "expected"),
        [
            ("UPI/DR/412345678901/SWIGGY/YESB/swiggy.food@ybl/Pay", "SWIGGY"),
            ("UPI-ZOMATO LTD-zomato@hdfcbank-HDFC0000001-412345", "ZOMATO"),
            ("UPI/412345/Pay/UBER/ICIC/uber.pay@icici", "UBER"),
            ("POS 4321XXXXXX1234 DMART AVENUE SUPERMARKETS MUMBAI", "DMART AVENUE SUPERMARTS"),
            ("IMPS-412345678901-RAHUL SHARMA-Transfer", "RAHUL SHARMA"),
            ("NACH/BAJAJ FINANCE/412345", "BAJAJ FINANCE"),
        ],
    )
    def test_picks_the_merchant_segment(self, narration, expected):
        candidate = extract_merchant_candidate(narration)
        # A known merchant is returned outright; otherwise the richest segment.
        assert expected.split()[0] in candidate

    def test_a_dictionary_keyword_wins_over_a_longer_segment(self):
        """A salary credit names the employer and the word SALARY. SALARY is in
        the dictionary, so it is returned: for categorization the rail matters
        more than which company paid."""
        assert extract_merchant_candidate("NEFT-SBIN0001234-ACME CORP-SALARY") == "SALARY"

    def test_discards_ifsc_codes(self):
        assert "SBIN0001234" not in extract_merchant_candidate(
            "NEFT-SBIN0001234-ACME CORP-998877"
        )

    def test_discards_bank_code_fragments(self):
        candidate = extract_merchant_candidate(
            "UPI/DR/412345678901/SWIGGY/YESB/swiggy.food@ybl/Pay"
        )
        assert "YESB" not in candidate

    def test_discards_the_handle_segment(self):
        candidate = extract_merchant_candidate("UPI-SWIGGY-swiggy.food@ybl-412345")
        assert "@" not in candidate

    def test_blank_narration(self):
        assert extract_merchant_candidate("") == ""


class TestParseNarration:
    """End-to-end, on the examples from the project specification."""

    @pytest.mark.parametrize(
        ("narration", "mode", "merchant", "handle"),
        [
            (
                "UPI/DR/412345678901/SWIGGY/YESB/swiggy.food@ybl/Pay",
                "UPI",
                "SWIGGY",
                "swiggy.food@ybl",
            ),
            (
                "UPI-ZOMATO LTD-zomato@hdfcbank-HDFC0000001-412345",
                "UPI",
                "ZOMATO",
                "zomato@hdfcbank",
            ),
            ("POS 4321XXXX DMART AVENUE SUPERMARKETS", "POS", "DMART", ""),
            ("NETFLIX.COM", "CARD", "NETFLIX", ""),
            ("ATW-512345XXXXXX1234-S1ANMU12-MUMBAI", "ATM", "ATM WITHDRAWAL", ""),
        ],
    )
    def test_specification_examples(self, narration, mode, merchant, handle):
        features = parse_narration(narration)
        assert features.mode == mode
        assert features.merchant == merchant
        assert features.upi_handle == handle

    def test_atm_has_no_merchant(self):
        """An ATM narration holds a terminal id, not a shop; treating it as a
        merchant would invent hundreds of one-off merchants."""
        features = parse_narration("ATW-512345XXXXXX1234-S1ANMU12-MUMBAI")
        assert features.merchant == "ATM WITHDRAWAL"
        assert features.merchant_category == "Cash"
        assert not features.is_person

    def test_peer_transfer_is_marked_and_not_a_merchant(self):
        features = parse_narration("UPI/P2A/412345678901/rahul.sharma1992@oksbi/Split")
        assert features.is_person
        assert features.merchant == "PERSON"

    def test_named_individual_on_neft_is_a_person(self):
        features = parse_narration("IMPS-412345678901-PRIYA MENON-Transfer")
        assert features.is_person

    def test_a_company_on_neft_is_not_a_person(self):
        features = parse_narration("NEFT-SBIN0001234-BAJAJ FINANCE-998877")
        assert not features.is_person
        assert features.merchant == "BAJAJ FINANCE"

    def test_known_merchant_carries_its_category(self):
        features = parse_narration("UPI-BLINKIT-blinkit@ybl-412345")
        assert features.merchant == "BLINKIT"
        assert features.merchant_category == "Groceries"

    def test_unknown_merchant_has_no_category(self):
        features = parse_narration("UPI/412345/SHREE GANESH PROVISION/stores@ybl/Pay")
        assert features.merchant_category is None

    def test_blank_narration_does_not_crash(self):
        features = parse_narration("")
        assert features.mode == "OTHER"
        assert features.merchant == ""


class TestAmountBucket:
    @pytest.mark.parametrize(
        ("amount", "bucket"),
        [
            (45, "tiny"),
            (450, "small"),
            (1500, "medium"),
            (8000, "large"),
            (25000, "very_large"),
            (92000, "huge"),
        ],
    )
    def test_bands(self, amount, bucket):
        assert amount_bucket(amount) == bucket

    def test_unparseable_amount(self):
        assert amount_bucket("not a number") == "unknown"
        assert amount_bucket(None) == "unknown"


class TestAddFeatures:
    def test_adds_every_feature_column(self, sample_rows):
        out = add_features(sample_rows)
        for column in ("mode", "merchant", "upi_handle", "is_person", "counterparty_ref"):
            assert column in out.columns

    def test_preserves_the_original_rows(self, sample_rows):
        out = add_features(sample_rows)
        assert len(out) == len(sample_rows)
        assert out["amount"].tolist() == sample_rows["amount"].tolist()

    def test_counterparty_ref_uses_the_canonical_merchant(self, sample_rows):
        """A resolved merchant is the better grouping key: it has already
        collapsed every spelling variant, and one merchant can pay through
        several handles. Grouping those by handle would split a single
        subscription into separate series and hide it from the recurring
        detector."""
        out = add_features(sample_rows)
        swiggy = out[out["narration"].str.contains("SWIGGY")].iloc[0]
        assert swiggy["counterparty_ref"] == "SWIGGY"

    def test_several_handles_for_one_merchant_group_together(self):
        """The same shop paid through two handles must group as one."""
        import pandas as pd

        df = pd.DataFrame(
            {
                "narration": [
                    "UPI-NOBROKER-nobroker.pay@ybl-412345",
                    "UPI-NOBROKER-nobrokerindia@icici-998877",
                ]
            }
        )
        out = add_features(df)
        assert out["counterparty_ref"].nunique() == 1

    def test_counterparty_ref_falls_back_to_the_handle(self):
        """For a merchant the dictionary does not know, the handle is stabler
        than whatever name the bank printed."""
        import pandas as pd

        out = add_features(
            pd.DataFrame({"narration": ["UPI/412345/SHREE GANESH PROVISION/stores@ybl/Pay"]})
        )
        assert out["counterparty_ref"].iloc[0] == "stores@ybl"

    def test_counterparty_ref_falls_back_to_the_merchant(self, sample_rows):
        out = add_features(sample_rows)
        netflix = out[out["narration"] == "NETFLIX.COM"].iloc[0]
        assert netflix["counterparty_ref"] == "NETFLIX"

    def test_empty_frame(self):
        import pandas as pd

        out = add_features(pd.DataFrame({"narration": pd.Series(dtype="string")}))
        assert out.empty
        assert "mode" in out.columns


class TestAgainstGeneratedData:
    """The synthetic generator knows each transaction's true merchant and mode,
    so it measures extraction quality rather than just asserting it works."""

    @pytest.fixture(scope="class")
    def labelled(self):
        from fincat.synthetic.statements import SyntheticProfile, generate_statement

        df = generate_statement(SyntheticProfile(months=6, seed=41))
        return add_features(df)

    def test_mode_is_mostly_recovered(self, labelled):
        # CARD and POS are the same rail printed two ways; count them as one.
        equivalent = {"POS": "CARD"}
        predicted = labelled["mode"].map(lambda m: equivalent.get(m, m))
        truth = labelled["true_mode"].map(lambda m: equivalent.get(m, m))
        accuracy = (predicted == truth).mean()
        assert accuracy > 0.90, f"mode accuracy {accuracy:.1%}"

    def test_merchant_is_mostly_recovered(self, labelled):
        business = labelled[~labelled["true_is_person"] & (labelled["true_mode"] != "ATM")]
        hit = business["merchant"] == business["true_merchant"]
        accuracy = hit.mean()
        assert accuracy > 0.85, f"merchant accuracy {accuracy:.1%}"

    def test_people_are_identified(self, labelled):
        people = labelled[labelled["true_is_person"]]
        recall = people["is_person"].mean()
        assert recall > 0.75, f"person recall {recall:.1%}"

    def test_businesses_are_not_called_people(self, labelled):
        business = labelled[~labelled["true_is_person"]]
        false_rate = business["is_person"].mean()
        assert false_rate < 0.05, f"false person rate {false_rate:.1%}"

    def test_known_merchants_get_a_dictionary_category(self, labelled):
        business = labelled[~labelled["true_is_person"] & (labelled["true_mode"] != "ATM")]
        coverage = business["merchant_category"].notna().mean()
        assert coverage > 0.85, f"dictionary coverage {coverage:.1%}"


class TestFuzzyMatchNeedsAliasCoverage:
    """A subset match in the wrong direction is not a match.

    ``token_set_ratio`` returns a perfect 100 whenever one string's tokens are a
    subset of the other's, in either direction, and only one of those directions
    means anything. A bare ``SBI`` scored 100 against ``SBI CARD``,
    ``SBI MUTUAL FUND`` and ``SBI FUNDS`` simultaneously - three different
    categories - and which one won was down to the order the library returned
    them in. Found while chasing a person's UPI narration that was categorized
    as Transport because its trailing ``Paytm`` token matched ``PAYTM FASTAG``.
    """

    @pytest.mark.parametrize("probe", ["PAYTM", "SBI", "GOOGLE"])
    def test_a_bare_brand_token_does_not_claim_a_specific_product(self, probe):
        # Better to send these to the model, which at least reports low
        # confidence, than to assert a category picked by list order.
        assert normalize_merchant(probe).category is None

    @pytest.mark.parametrize(
        ("probe", "expected"),
        [
            ("SWIGGYY", "SWIGGY"),            # misspelling
            ("SWIGGY INSTAMART", "SWIGGY"),   # extra words in the probe are fine
            ("ZOMATO LTD", "ZOMATO"),         # legal suffix
            ("AMAZON PAY", "AMAZON"),         # generic word in the alias
            ("MORE RETAIL", "MORE RETAIL"),   # generic store word on both sides
        ],
    )
    def test_genuine_matches_still_resolve(self, probe, expected):
        assert normalize_merchant(probe).name == expected

    def test_a_generic_store_word_is_not_held_against_the_alias(self):
        # clean_merchant strips RETAIL from the narration, so it must strip it
        # from the alias too or the comparison is between unlike things.
        assert normalize_merchant("MORE").category == "Groceries"



    def test_the_trailing_psp_token_no_longer_hijacks_the_category(self):
        features = parse_narration(
            "UPI-VIKRAM SINGH-9879852004@apl-SBIN0000001-681824827917-Paytm"
        )
        assert features.merchant_category != "Transport"


class TestBareBankTokensAreNotMerchants:
    """A bank name on its own is the rail, not the payee.

    ``UPI-VIKRAM SINGH-9879852004@apl-SBIN0000001-...-Paytm`` names three banks
    and no merchant. A bare ``HDFC`` used to fuzzy-match the alias ``HDFCL`` at
    88.9 - one character of difference in a five-character string is cheap
    enough to clear the threshold - so every narration mentioning HDFC as the
    rail was confidently categorized as an EMI payment.
    """

    @pytest.mark.parametrize(
        "token", ["HDFC", "ICICI", "SBI", "AXIS", "KOTAK", "PAYTM", "PHONEPE"]
    )
    def test_a_bare_bank_token_claims_no_category(self, token):
        assert normalize_merchant(token).category is None

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("HDFC ERGO", "Health"),
            ("HDFC LOAN", "EMI & loans"),
            ("HDFC MUTUAL FUND", "Investments"),
        ],
    )
    def test_a_bank_plus_a_distinguishing_word_still_resolves(self, name, expected):
        # The rejection applies only when the bank name is the whole candidate.
        # Stripping the bank instead would destroy these outright.
        assert normalize_merchant(name).category == expected

    def test_a_listed_abbreviation_still_matches_exactly(self):
        # HDFCL is rejected as a fuzzy match for HDFC but is still a real alias,
        # so a narration that actually contains it resolves.
        assert normalize_merchant("HDFCL").name == "HDFC LOAN"

    def test_the_rule_does_not_swallow_genuine_fuzzy_matches(self):
        assert normalize_merchant("SWIGGYY").name == "SWIGGY"
