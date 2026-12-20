"""The unified schema contract."""

from __future__ import annotations

import pandas as pd
import pytest

from fincat.schema import (
    ALL_COLUMNS,
    CREDIT,
    DEBIT,
    RAW_COLUMNS,
    SchemaError,
    coerce_dtypes,
    empty_frame,
    ensure_columns,
    make_txn_id,
    validate_raw,
)


def _good_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-12-01", "2026-12-02"]),
            "narration": ["UPI/DR/1/SWIGGY/YESB/swiggy@ybl/Pay", "NEFT-ACME-SALARY"],
            "amount": [450.0, 60000.0],
            "direction": [DEBIT, CREDIT],
            "balance": [23550.0, 83550.0],
            "bank": ["HDFC", "HDFC"],
            "account_mask": ["XXXX1234", "XXXX1234"],
        }
    )


class TestTxnId:
    def test_is_deterministic(self):
        a = make_txn_id("2026-12-14", 450.0, "SWIGGY", 23550.0, "XXXX1234")
        b = make_txn_id("2026-12-14", 450.0, "SWIGGY", 23550.0, "XXXX1234")
        assert a == b

    def test_narration_whitespace_and_case_do_not_matter(self):
        a = make_txn_id("2026-12-14", 450.0, "UPI/DR/1/SWIGGY  /YESB", 100.0)
        b = make_txn_id("2026-12-14", 450.0, "upi/dr/1/swiggy /yesb", 100.0)
        assert a == b

    def test_amount_formatting_is_normalized(self):
        assert make_txn_id("2026-12-14", 450, "X", 1.0) == make_txn_id(
            "2026-12-14", 450.00, "X", 1.0
        )

    def test_date_format_does_not_matter(self):
        assert make_txn_id("2026-12-14", 1.0, "X") == make_txn_id(
            pd.Timestamp("2026-12-14"), 1.0, "X"
        )

    def test_different_amount_gives_different_id(self):
        assert make_txn_id("2026-12-14", 450.0, "X", 1.0) != make_txn_id(
            "2026-12-14", 451.0, "X", 1.0
        )

    def test_balance_disambiguates_identical_transactions(self):
        """Two ₹50 chai payments to the same shop on the same day stay distinct."""
        a = make_txn_id("2026-12-14", 50.0, "UPI/DR/1/CHAI POINT", 1000.0)
        b = make_txn_id("2026-12-14", 50.0, "UPI/DR/1/CHAI POINT", 950.0)
        assert a != b

    def test_handles_missing_values(self):
        assert make_txn_id(None, None, None) != ""
        assert len(make_txn_id(pd.NaT, float("nan"), "")) == 16

    def test_id_length(self):
        assert len(make_txn_id("2026-12-14", 450.0, "SWIGGY")) == 16


class TestFrameHelpers:
    def test_empty_frame_has_all_columns(self):
        df = empty_frame()
        assert list(df.columns) == list(ALL_COLUMNS)
        assert len(df) == 0

    def test_ensure_columns_adds_missing(self):
        out = ensure_columns(_good_rows())
        assert list(out.columns) == list(ALL_COLUMNS)
        assert out["category"].isna().all()

    def test_ensure_columns_keeps_extras_at_the_end(self):
        df = _good_rows()
        df["my_extra"] = 1
        out = ensure_columns(df)
        assert out.columns[-1] == "my_extra"

    def test_ensure_columns_preserves_data(self):
        out = ensure_columns(_good_rows())
        assert out["amount"].tolist() == [450.0, 60000.0]

    def test_coerce_dtypes(self):
        df = _good_rows()
        df["amount"] = df["amount"].astype(str)
        df["date"] = df["date"].astype(str)
        out = coerce_dtypes(df)
        assert pd.api.types.is_float_dtype(out["amount"])
        assert pd.api.types.is_datetime64_any_dtype(out["date"])


class TestValidateRaw:
    def test_accepts_good_rows(self):
        assert validate_raw(_good_rows()) == []

    def test_rejects_missing_columns(self):
        with pytest.raises(SchemaError, match="missing required columns"):
            validate_raw(_good_rows().drop(columns=["balance"]))

    def test_reports_missing_columns_without_strict(self):
        problems = validate_raw(_good_rows().drop(columns=["balance"]), strict=False)
        assert any("missing required columns" in p for p in problems)

    def test_rejects_bad_direction(self):
        df = _good_rows()
        df.loc[0, "direction"] = "DR"
        with pytest.raises(SchemaError, match="invalid direction"):
            validate_raw(df)

    def test_rejects_negative_amount(self):
        df = _good_rows()
        df.loc[0, "amount"] = -450.0
        with pytest.raises(SchemaError, match="negative amount"):
            validate_raw(df)

    def test_rejects_zero_amount(self):
        df = _good_rows()
        df.loc[0, "amount"] = 0.0
        with pytest.raises(SchemaError, match="zero amount"):
            validate_raw(df)

    def test_rejects_unparsed_date(self):
        df = _good_rows()
        df.loc[0, "date"] = pd.NaT
        with pytest.raises(SchemaError, match="no usable date"):
            validate_raw(df)

    def test_rejects_blank_narration(self):
        df = _good_rows()
        df.loc[0, "narration"] = "   "
        with pytest.raises(SchemaError, match="blank narration"):
            validate_raw(df)

    def test_empty_frame_is_reported(self):
        problems = validate_raw(empty_frame(RAW_COLUMNS), strict=False)
        assert any("no transactions" in p for p in problems)

    def test_collects_several_problems_at_once(self):
        df = _good_rows()
        df.loc[0, "amount"] = -1.0
        df.loc[1, "direction"] = "DR"
        problems = validate_raw(df, strict=False)
        assert len(problems) >= 2
