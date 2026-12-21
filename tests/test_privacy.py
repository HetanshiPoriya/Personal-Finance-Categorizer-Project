"""Tests for export anonymization.

``privacy.anonymize_on_export`` sat in the config unread for the whole build,
so every export carried raw bank narrations. These tests pin down what the
scrub removes and, just as importantly, what it leaves alone: an export that
strips the amounts is no more useful than one that names people.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fincat.privacy import (
    CLEARED_COLUMNS,
    PERSON_NARRATION,
    AnonymizationReport,
    anonymize_frame,
)


def _frame() -> pd.DataFrame:
    """Two person transfers (one repeated) and two genuine businesses."""
    return pd.DataFrame(
        {
            "txn_id": ["a1", "b2", "c3", "d4"],
            "date": pd.to_datetime(
                ["2026-11-01", "2026-11-03", "2026-11-05", "2026-11-09"]
            ),
            "narration": [
                "UPI/DR/412345/PRIYA SHARMA/HDFC/priya.sharma@okaxis/Pay",
                "NETFLIX.COM",
                "UPI/DR/998877/PRIYA SHARMA/HDFC/priya.sharma@okaxis/Pay",
                "UPI-SWIGGY-swiggy.food@ybl-YESB0000001-412345-Pay",
            ],
            "amount": [2500.0, 649.0, 1200.0, 450.0],
            "merchant": ["PRIYA SHARMA", "NETFLIX", "PRIYA SHARMA", "SWIGGY"],
            "merchant_raw": ["PRIYA SHARMA", "NETFLIX", "PRIYA SHARMA", "SWIGGY"],
            "upi_handle": [
                "priya.sharma@okaxis",
                None,
                "priya.sharma@okaxis",
                "swiggy.food@ybl",
            ],
            "is_person": [True, False, True, False],
            "counterparty_ref": ["412345", "REF003", "998877", "412345"],
            "account_mask": ["4321", "4321", "4321", "4321"],
            "category": [
                "Transfers (people)",
                "Subscriptions & entertainment",
                "Transfers (people)",
                "Food & dining",
            ],
        }
    )


class TestWhatIsRemoved:
    def test_person_narrations_are_replaced(self):
        out, report = anonymize_frame(_frame())

        assert out["narration"].tolist() == [
            PERSON_NARRATION,
            "NETFLIX.COM",
            PERSON_NARRATION,
            "UPI-SWIGGY-swiggy.food@ybl-YESB0000001-412345-Pay",
        ]
        assert report.narrations_redacted == 2

    def test_no_personal_name_survives_anywhere(self):
        """The real check: the name must not appear in any cell at all."""
        out, _ = anonymize_frame(_frame())

        # str() per cell, not .astype(str): newer pandas leaves a missing
        # value as NaN rather than the string "nan".
        haystack = [str(cell).upper() for cell in out.to_numpy().ravel()]
        assert not any("PRIYA" in cell for cell in haystack)

    def test_personal_handles_are_masked_but_keep_the_bank(self):
        out, report = anonymize_frame(_frame())

        assert out["upi_handle"].iloc[0] == "<person-1>@okaxis"
        assert out["upi_handle"].iloc[2] == "<person-1>@okaxis"
        assert report.handles_masked == 2

    def test_reference_numbers_and_account_mask_are_cleared(self):
        out, report = anonymize_frame(_frame())

        for column in CLEARED_COLUMNS:
            assert set(out[column]) == {""}
        assert sorted(report.columns_cleared) == sorted(CLEARED_COLUMNS)

    def test_txn_ids_are_rehashed(self):
        original = _frame()
        out, _ = anonymize_frame(original)

        assert set(out["txn_id"]) & set(original["txn_id"]) == set()
        assert all(len(value) == 16 for value in out["txn_id"])

    def test_rehashing_can_be_turned_off(self):
        out, _ = anonymize_frame(_frame(), rehash_ids=False)

        assert out["txn_id"].tolist() == ["a1", "b2", "c3", "d4"]


class TestWhatIsKept:
    def test_business_rows_are_untouched(self):
        original = _frame()
        out, _ = anonymize_frame(original)

        business = out.iloc[[1, 3]]
        assert business["narration"].tolist() == original["narration"].iloc[[1, 3]].tolist()
        assert business["merchant"].tolist() == ["NETFLIX", "SWIGGY"]
        assert business["upi_handle"].iloc[1] == "swiggy.food@ybl"

    def test_amounts_dates_and_categories_survive(self):
        original = _frame()
        out, _ = anonymize_frame(original)

        assert out["amount"].tolist() == original["amount"].tolist()
        assert out["date"].tolist() == original["date"].tolist()
        assert out["category"].tolist() == original["category"].tolist()

    def test_the_same_person_keeps_one_pseudonym(self):
        """Repeat transfers stay linkable, which is the point of a pseudonym."""
        out, report = anonymize_frame(_frame())

        assert out["merchant"].iloc[0] == out["merchant"].iloc[2] == "<person-1>"
        assert report.people == 1

    def test_different_people_get_different_pseudonyms(self):
        frame = _frame()
        frame.loc[2, ["merchant", "merchant_raw", "upi_handle"]] = [
            "RAHUL VERMA",
            "RAHUL VERMA",
            "rahul.verma@okicici",
        ]

        out, report = anonymize_frame(frame)

        assert out["merchant"].iloc[0] != out["merchant"].iloc[2]
        assert report.people == 2

    def test_the_input_frame_is_not_modified(self):
        original = _frame()
        before = original.copy()

        anonymize_frame(original)

        pd.testing.assert_frame_equal(original, before)


class TestTolerance:
    def test_an_empty_frame_is_handled(self):
        out, report = anonymize_frame(pd.DataFrame())

        assert out.empty
        assert report.rows == 0
        assert not report.changed_anything

    def test_a_partial_view_without_is_person_is_safe(self):
        """A view may lack the column; nothing should be assumed to be a person."""
        frame = _frame().drop(columns=["is_person", "upi_handle"])

        out, report = anonymize_frame(frame)

        assert report.narrations_redacted == 0
        assert out["merchant"].tolist() == frame["merchant"].tolist()

    @pytest.mark.parametrize("flag", ["true", "True", "1", "yes"])
    def test_is_person_is_read_from_strings_too(self, flag):
        """SQLite round-trips booleans as text, so accept the string forms."""
        frame = _frame()
        frame["is_person"] = [flag, "false", flag, "false"]

        _, report = anonymize_frame(frame)

        assert report.narrations_redacted == 2

    def test_missing_is_person_values_are_not_people(self):
        frame = _frame()
        frame["is_person"] = [None, pd.NA, True, False]

        _, report = anonymize_frame(frame)

        assert report.narrations_redacted == 1


class TestReport:
    def test_the_summary_says_what_was_done(self):
        _, report = anonymize_frame(_frame())

        summary = report.summary()
        assert "4 rows" in summary
        assert "narration(s) removed" in summary
        assert "UPI handle(s) masked" in summary

    def test_a_clean_frame_says_nothing_needed_removing(self):
        frame = _frame()
        frame["is_person"] = False
        frame = frame.drop(columns=list(CLEARED_COLUMNS))

        _, report = anonymize_frame(frame)

        assert not report.changed_anything
        assert "Nothing needed removing" in report.summary()

    def test_report_counts_default_to_zero(self):
        assert AnonymizationReport().rows == 0
        assert not AnonymizationReport().changed_anything


class TestAgainstGroundTruth:
    """Does any *real* individual survive the scrub?

    The anonymizer trusts ``is_person``, which is a heuristic, so the useful
    question is not whether it scrubbed what it believed were people but
    whether a genuine individual got through. The synthetic generator knows,
    because it carries ``true_is_person``.

    The usual caveat applies: the detector was built against this generator's
    notion of a person, so a clean result here validates the wiring rather
    than proving real-world coverage.
    """

    @staticmethod
    def _categorized(seed: int):
        from fincat.categorize.predict import categorize_transactions
        from fincat.features.narration import add_features
        from fincat.parsing.normalize import normalize
        from fincat.synthetic.statements import SyntheticProfile, generate_statement

        raw = generate_statement(
            SyntheticProfile(bank="HDFC", account_mask="4321", months=14, seed=seed)
        )
        txns, _ = normalize(raw, bank="HDFC", account_mask="4321")
        truth = raw["true_is_person"].to_numpy()[: len(txns)]
        txns = add_features(txns)
        txns = categorize_transactions(txns)
        txns["true_is_person"] = truth
        return txns

    def test_no_genuine_individual_survives_the_scrub(self):
        txns = self._categorized(seed=7)
        clean, _ = anonymize_frame(txns)

        real = txns["true_is_person"].fillna(False).astype(bool)
        assert real.sum() > 20, "fixture should contain person transfers to scrub"

        survivors = [
            index
            for index in txns.index[real]
            if "person-to-person" not in str(clean.at[index, "narration"])
        ]

        assert not survivors, (
            f"{len(survivors)} genuinely person-to-person narration(s) survived "
            f"the scrub, e.g. {clean.loc[survivors[:2], 'narration'].tolist()}"
        )

    def test_no_personal_handle_survives_unmasked(self):
        txns = self._categorized(seed=11)
        clean, _ = anonymize_frame(txns)

        real = txns["true_is_person"].fillna(False).astype(bool)
        unmasked = [
            str(clean.at[index, "upi_handle"])
            for index in txns.index[real]
            if "@" in str(clean.at[index, "upi_handle"])
            and "<person-" not in str(clean.at[index, "upi_handle"])
        ]

        assert not unmasked, f"unmasked personal handles survived: {unmasked[:3]}"

    def test_the_scrub_errs_towards_over_redaction(self):
        """Over-flagging costs usefulness; under-flagging costs privacy."""
        txns = self._categorized(seed=3)

        flagged = txns["is_person"].fillna(False).astype(bool)
        real = txns["true_is_person"].fillna(False).astype(bool)

        missed = int((real & ~flagged).sum())
        over = int((flagged & ~real).sum())

        assert missed == 0, f"{missed} real individuals were not flagged"
        assert over >= 0  # documented and acceptable: it only redacts extra
