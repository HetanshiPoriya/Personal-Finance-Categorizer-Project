"""Date parsing, amount parsing, dedupe and the balance check."""

from __future__ import annotations

import pandas as pd
import pytest

from fincat.parsing.normalize import (
    check_running_balance,
    deduplicate,
    direction_from_columns,
    normalize,
    parse_amount,
    parse_balance,
    parse_date,
    parse_direction,
)
from fincat.schema import CREDIT, DEBIT


class TestParseDate:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("14/12/2026", "2026-12-14"),
            ("14-12-2026", "2026-12-14"),
            ("14.12.2026", "2026-12-14"),
            ("14/12/26", "2026-12-14"),
            ("14-Dec-2026", "2026-12-14"),
            ("14-Dec-26", "2026-12-14"),
            ("14 Dec 2026", "2026-12-14"),
            ("14 December 2026", "2026-12-14"),
            ("2026-12-14", "2026-12-14"),
            ("14Dec2026", "2026-12-14"),
        ],
    )
    def test_indian_formats(self, text, expected):
        assert parse_date(text) == pd.Timestamp(expected)

    def test_dayfirst_is_the_default(self):
        """05/06/2026 is 5 June in India, not 6 May."""
        assert parse_date("05/06/2026") == pd.Timestamp("2026-06-05")

    def test_dayfirst_can_be_turned_off(self):
        assert parse_date("05/06/2026", dayfirst=False) == pd.Timestamp("2026-05-06")

    def test_strips_trailing_time(self):
        assert parse_date("14/12/2026 (13:45)") == pd.Timestamp("2026-12-14")

    def test_accepts_timestamp_and_datetime(self):
        assert parse_date(pd.Timestamp("2026-12-14 09:30")) == pd.Timestamp("2026-12-14")

    @pytest.mark.parametrize("value", ["", "   ", None, pd.NaT, "Total", "Closing Balance", "---"])
    def test_rejects_non_dates(self, value):
        assert parse_date(value) is None

    def test_normalizes_to_midnight(self):
        assert parse_date("14-Dec-2026").hour == 0


class TestParseAmount:
    @pytest.mark.parametrize(
        ("text", "value"),
        [
            ("450", 450.0),
            ("450.00", 450.0),
            ("1,234.56", 1234.56),
            ("1,23,456.78", 123456.78),  # Indian digit grouping
            ("Rs. 1,234.56", 1234.56),
            ("INR 2,500", 2500.0),
            ("  899.50  ", 899.50),
        ],
    )
    def test_plain_amounts(self, text, value):
        assert parse_amount(text).value == pytest.approx(value)

    def test_credit_suffix_sets_direction(self):
        parsed = parse_amount("60,000.00 Cr")
        assert parsed.value == pytest.approx(60000.0)
        assert parsed.direction == CREDIT

    def test_debit_suffix_sets_direction(self):
        parsed = parse_amount("450.00 Dr")
        assert parsed.value == pytest.approx(450.0)
        assert parsed.direction == DEBIT

    def test_bracketed_negative_is_a_debit(self):
        parsed = parse_amount("(450.00)")
        assert parsed.value == pytest.approx(450.0)
        assert parsed.direction == DEBIT

    def test_trailing_minus_is_a_debit(self):
        parsed = parse_amount("450.00-")
        assert parsed.value == pytest.approx(450.0)
        assert parsed.direction == DEBIT

    def test_negative_number_keeps_amount_positive(self):
        parsed = parse_amount(-450.0)
        assert parsed.value == pytest.approx(450.0)
        assert parsed.direction == DEBIT

    @pytest.mark.parametrize("value", ["", "   ", "-", "NA", "N/A", None, "abc", "--"])
    def test_rejects_non_amounts(self, value):
        assert parse_amount(value).value is None

    def test_rejects_booleans(self):
        assert parse_amount(True).value is None


class TestParseBalance:
    """A balance is signed, unlike an amount: an overdrawn account is negative."""

    def test_positive_balance(self):
        assert parse_balance("23,550.00") == pytest.approx(23550.0)

    def test_negative_balance_stays_negative(self):
        assert parse_balance("-220.41") == pytest.approx(-220.41)

    def test_dr_balance_is_negative(self):
        assert parse_balance("220.41 Dr") == pytest.approx(-220.41)

    def test_cr_balance_is_positive(self):
        assert parse_balance("23,550.00 Cr") == pytest.approx(23550.0)

    def test_missing_balance(self):
        assert parse_balance("") is None

    def test_amount_magnitude_is_unaffected(self):
        """The amount column keeps magnitude plus a separate direction."""
        assert parse_amount("-450.00").value == pytest.approx(450.0)
        assert parse_amount("-450.00").direction == DEBIT


class TestDirection:
    @pytest.mark.parametrize("text", ["DR", "Dr", "debit", "WITHDRAWAL", "-"])
    def test_debit_words(self, text):
        assert parse_direction(text) == DEBIT

    @pytest.mark.parametrize("text", ["CR", "Cr", "credit", "DEPOSIT", "+"])
    def test_credit_words(self, text):
        assert parse_direction(text) == CREDIT

    def test_unknown_returns_none(self):
        assert parse_direction("something else") is None

    def test_two_columns_debit(self):
        assert direction_from_columns("450.00", "") == (450.0, DEBIT)

    def test_two_columns_credit(self):
        assert direction_from_columns("", "60,000.00") == (60000.0, CREDIT)

    def test_two_columns_zero_is_treated_as_blank(self):
        assert direction_from_columns("0.00", "1,500.00") == (1500.0, CREDIT)

    def test_two_columns_both_blank(self):
        assert direction_from_columns("", "") == (None, None)

    def test_two_columns_both_filled_picks_the_larger(self):
        amount, direction = direction_from_columns("100.00", "900.00")
        assert (amount, direction) == (900.0, CREDIT)


class TestBalanceCheck:
    def _frame(self, balances, amounts, directions):
        return pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"]),
                "amount": amounts,
                "direction": directions,
                "balance": balances,
            }
        )

    def test_passes_on_consistent_balances(self):
        df = self._frame([10000.0, 9550.0, 9550.0 + 2000], [500.0, 450.0, 2000.0], [DEBIT, DEBIT, CREDIT])
        result = check_running_balance(df)
        assert result.passed
        assert result.checked == 2
        assert result.mismatches == 0

    def test_catches_a_dropped_row(self):
        """A row the extractor missed shows up as a balance that does not add up."""
        df = self._frame([10000.0, 9550.0, 7000.0], [500.0, 450.0, 450.0], [DEBIT, DEBIT, DEBIT])
        result = check_running_balance(df)
        assert not result.passed
        assert result.mismatches == 1
        assert result.max_gap == pytest.approx(2100.0)
        assert "largest gap" in result.describe()

    def test_tolerates_rounding(self):
        df = self._frame([10000.0, 9549.99, 9099.99], [500.0, 450.0, 450.0], [DEBIT, DEBIT, DEBIT])
        result = check_running_balance(df, tolerance=0.02)
        assert result.passed

    def test_skipped_without_a_balance_column(self):
        df = pd.DataFrame({"amount": [1.0], "direction": [DEBIT]})
        result = check_running_balance(df)
        assert result.skipped
        assert result.passed
        assert "no balance column" in result.describe()

    def test_skipped_with_too_few_balances(self):
        df = self._frame([10000.0, None, None], [500.0, 450.0, 450.0], [DEBIT] * 3)
        assert check_running_balance(df).skipped

    def test_mismatch_ratio(self):
        df = self._frame([10000.0, 5000.0, 1000.0], [500.0, 450.0, 450.0], [DEBIT] * 3)
        result = check_running_balance(df)
        assert result.mismatch_ratio == pytest.approx(1.0)


class TestDeduplicate:
    def test_removes_repeated_txn_ids(self):
        df = pd.DataFrame({"txn_id": ["a", "b", "a", "c"], "amount": [1, 2, 1, 3]})
        out, removed = deduplicate(df)
        assert removed == 1
        assert out["txn_id"].tolist() == ["a", "b", "c"]

    def test_keeps_the_first_occurrence(self):
        df = pd.DataFrame({"txn_id": ["a", "a"], "amount": [1, 99]})
        out, _ = deduplicate(df)
        assert out["amount"].tolist() == [1]

    def test_no_op_without_the_column(self):
        df = pd.DataFrame({"amount": [1, 2]})
        out, removed = deduplicate(df)
        assert removed == 0
        assert len(out) == 2


class TestNormalize:
    def _raw(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "date": ["01/12/2026", "03/12/2026", "05/12/2026"],
                "narration": [
                    "UPI/DR/412345678901/SWIGGY/YESB/swiggy.food@ybl/Pay",
                    "POS 4321XXXX DMART   AVENUE  SUPERMARKETS",
                    "NEFT-SBIN0001234-ACME CORP-SALARY",
                ],
                "amount": ["450.00", "2,310.50", "60,000.00 Cr"],
                "direction": ["DR", "Dr", ""],
                "balance": ["23,550.00", "21,239.50", "81,239.50"],
                "bank": ["HDFC"] * 3,
                "account_mask": ["XXXX1234"] * 3,
            }
        )

    def test_produces_typed_schema(self):
        out, _ = normalize(self._raw())
        assert pd.api.types.is_datetime64_any_dtype(out["date"])
        assert pd.api.types.is_float_dtype(out["amount"])
        assert out["txn_id"].notna().all()

    def test_infers_credit_from_the_cr_suffix(self):
        out, _ = normalize(self._raw())
        assert out.loc[out["narration"].str.contains("SALARY"), "direction"].iloc[0] == CREDIT

    def test_collapses_narration_whitespace(self):
        out, _ = normalize(self._raw())
        assert "DMART AVENUE SUPERMARKETS" in out["narration"].iloc[1]

    def test_sorts_by_date(self):
        out, _ = normalize(self._raw())
        assert out["date"].is_monotonic_increasing

    def test_balance_check_passes_on_consistent_data(self):
        _, warnings = normalize(self._raw())
        assert not any("Balance check failed" in w for w in warnings)

    def test_drops_footer_rows_without_a_date(self):
        raw = self._raw()
        raw.loc[len(raw)] = ["", "Closing Balance", "81,239.50", "", "", "HDFC", "XXXX1234"]
        out, warnings = normalize(raw)
        assert len(out) == 3
        assert any("Dropped" in w for w in warnings)

    def test_drops_zero_amount_rows(self):
        raw = self._raw()
        raw.loc[len(raw)] = ["06/12/2026", "NIL TXN", "0.00", "DR", "81,239.50", "HDFC", "XXXX1234"]
        out, _ = normalize(raw)
        assert len(out) == 3

    def test_overlapping_statements_do_not_double(self):
        """Re-uploading an overlapping month must not duplicate transactions."""
        raw = pd.concat([self._raw(), self._raw()], ignore_index=True)
        out, warnings = normalize(raw)
        assert len(out) == 3
        assert any("duplicate" in w for w in warnings)

    def test_bank_override_is_applied(self):
        out, _ = normalize(self._raw(), bank="ICICI")
        assert (out["bank"] == "ICICI").all()

    def test_account_mask_override_is_applied(self):
        out, _ = normalize(self._raw(), account_mask="XXXX9999")
        assert (out["account_mask"] == "XXXX9999").all()

    def test_reports_a_broken_balance_chain(self):
        raw = self._raw()
        raw.loc[1, "balance"] = "15,000.00"
        _, warnings = normalize(raw)
        assert any("Balance check failed" in w for w in warnings)

    def test_handles_missing_columns(self):
        raw = self._raw().drop(columns=["balance", "account_mask"])
        out, _ = normalize(raw)
        assert len(out) == 3
        assert out["balance"].isna().all()

    def test_empty_input(self):
        out, _ = normalize(pd.DataFrame())
        assert out.empty
