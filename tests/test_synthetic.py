"""The synthetic generator: it is both the demo data and the test ground truth,
so it has to be internally consistent."""

from __future__ import annotations

import random

import pandas as pd
import pytest

from fincat.config import load_categories
from fincat.parsing.csv_parser import parse_csv
from fincat.parsing.normalize import check_running_balance
from fincat.synthetic.narrations import (
    BANK_NARRATION_TEMPLATES,
    make_handle,
    render_narration,
)
from fincat.synthetic.statements import (
    DEFAULT_RECURRING,
    SyntheticProfile,
    generate_statement,
    write_csv,
)


@pytest.fixture(scope="module")
def statement() -> pd.DataFrame:
    return generate_statement(SyntheticProfile(months=14, seed=7))


class TestNarrations:
    def test_every_bank_covers_the_core_modes(self):
        for bank, templates in BANK_NARRATION_TEMPLATES.items():
            for mode in ("UPI", "CARD", "NEFT", "ATM"):
                assert mode in templates, f"{bank} has no {mode} template"

    def test_merchant_appears_in_the_narration(self):
        rng = random.Random(1)
        for bank in BANK_NARRATION_TEMPLATES:
            parts = render_narration("SWIGGY", bank=bank, mode="UPI", rng=rng)
            assert "SWIGGY" in parts.narration

    def test_upi_narration_carries_a_handle(self):
        parts = render_narration("ZOMATO", bank="HDFC", mode="UPI", rng=random.Random(2))
        assert parts.handle
        assert "@" in parts.handle

    def test_card_narration_has_no_handle(self):
        parts = render_narration("DMART", bank="HDFC", mode="CARD", rng=random.Random(3))
        assert parts.handle == ""

    def test_business_and_person_handles_differ_in_shape(self):
        rng = random.Random(4)
        business = make_handle("SWIGGY", rng, is_person=False)
        assert business.startswith("swiggy")
        person_handles = [make_handle("RAHUL SHARMA", rng, is_person=True) for _ in range(20)]
        # Many individual handles are a bare phone number.
        assert any(h.split("@")[0].startswith("9") and h.split("@")[0].isdigit() for h in person_handles)

    def test_sbi_credit_uses_the_by_transfer_prefix(self):
        rng = random.Random(5)
        credits = [
            render_narration("ACME", bank="SBI", mode="UPI", rng=rng, direction="CREDIT").narration
            for _ in range(10)
        ]
        assert all("/CR/" in n for n in credits)

    def test_unknown_bank_falls_back_without_crashing(self):
        parts = render_narration("SWIGGY", bank="NOT A BANK", mode="UPI", rng=random.Random(6))
        assert "SWIGGY" in parts.narration

    def test_unknown_mode_falls_back_to_the_merchant_name(self):
        parts = render_narration("SWIGGY", bank="HDFC", mode="CRYPTO", rng=random.Random(7))
        assert parts.narration == "SWIGGY"

    def test_is_deterministic_for_a_seed(self):
        a = render_narration("SWIGGY", bank="HDFC", mode="UPI", rng=random.Random(99)).narration
        b = render_narration("SWIGGY", bank="HDFC", mode="UPI", rng=random.Random(99)).narration
        assert a == b


class TestGeneratedStatement:
    def test_produces_a_year_or_more_of_data(self, statement):
        months = statement["date"].dt.to_period("M").nunique()
        assert months >= 13, "need 13+ months so seasonal methods can be tested"

    def test_has_enough_transactions_to_be_realistic(self, statement):
        assert len(statement) > 400

    def test_schema_columns_present(self, statement):
        for column in ("date", "narration", "amount", "direction", "balance", "bank"):
            assert column in statement.columns

    def test_amounts_are_positive(self, statement):
        assert (statement["amount"] > 0).all()

    def test_directions_are_valid(self, statement):
        assert set(statement["direction"]) <= {"DEBIT", "CREDIT"}

    def test_running_balance_is_internally_consistent(self, statement):
        """If the generator's own balances do not add up, no parser test built
        on it means anything."""
        result = check_running_balance(statement)
        assert result.passed, result.describe()

    def test_true_categories_are_real_categories(self, statement):
        known = set(load_categories().names)
        assert set(statement["true_category"]) <= known

    def test_dates_are_sorted(self, statement):
        assert statement["date"].is_monotonic_increasing

    def test_is_reproducible(self):
        a = generate_statement(SyntheticProfile(months=6, seed=42))
        b = generate_statement(SyntheticProfile(months=6, seed=42))
        pd.testing.assert_frame_equal(a, b)

    def test_different_seeds_give_different_data(self):
        a = generate_statement(SyntheticProfile(months=6, seed=1))
        b = generate_statement(SyntheticProfile(months=6, seed=2))
        assert len(a) != len(b) or not a["narration"].equals(b["narration"])


class TestGroundTruth:
    def test_salary_arrives_every_month(self, statement):
        salary = statement[statement["true_merchant"] == "SALARY"]
        months = statement["date"].dt.to_period("M").nunique()
        assert len(salary) == months
        assert (salary["direction"] == "CREDIT").all()

    def test_income_exceeds_spending(self, statement):
        """A plausible profile saves something; otherwise the balance walks to zero."""
        credits = statement.loc[statement["direction"] == "CREDIT", "amount"].sum()
        debits = statement.loc[statement["direction"] == "DEBIT", "amount"].sum()
        assert credits > debits

    @pytest.mark.parametrize("spec", DEFAULT_RECURRING, ids=lambda s: s.merchant)
    def test_each_recurring_merchant_appears_often_enough_to_detect(self, statement, spec):
        rows = statement[
            (statement["true_merchant"] == spec.merchant) & statement["true_recurring"]
        ]
        assert len(rows) >= 3, f"{spec.merchant} appears {len(rows)} times"

    def test_recurring_payments_land_on_a_stable_day(self, statement):
        netflix = statement[statement["true_merchant"] == "NETFLIX"]
        assert netflix["date"].dt.day.nunique() == 1

    def test_netflix_price_rise_is_present(self, statement):
        """A mid-history price change the recurring detector must tolerate."""
        amounts = set(statement.loc[statement["true_merchant"] == "NETFLIX", "amount"])
        assert amounts == {649.0, 699.0}

    def test_anomalies_are_injected_and_large(self, statement):
        anomalies = statement[statement["true_anomaly"]]
        assert len(anomalies) >= 3
        median_spend = statement.loc[statement["direction"] == "DEBIT", "amount"].median()
        assert (anomalies["amount"] > median_spend * 10).all()

    def test_festival_months_spend_more(self):
        df = generate_statement(SyntheticProfile(months=14, seed=11, n_anomalies=0))
        spend = df[df["direction"] == "DEBIT"].copy()
        spend["month"] = spend["date"].dt.month
        by_month = spend.groupby("month")["amount"].sum()
        festival = by_month.reindex([10, 11]).mean()
        ordinary = by_month.drop(index=[10, 11], errors="ignore").mean()
        assert festival > ordinary

    def test_person_transfers_are_marked(self, statement):
        people = statement[statement["true_category"] == "Transfers (people)"]
        assert len(people) > 0
        assert people["true_is_person"].all()

    def test_covers_many_categories(self, statement):
        assert statement["true_category"].nunique() >= 10

    def test_covers_many_payment_modes(self, statement):
        assert statement["true_mode"].nunique() >= 5


class TestCsvRoundTrip:
    @pytest.mark.parametrize("style", ["HDFC", "SBI", "ICICI", "AXIS"])
    def test_write_then_parse_recovers_every_row(self, tmp_path, style):
        """The generator writes a bank-style CSV; the parser must read it back
        exactly. This is the end-to-end check on header matching, amount
        parsing and the preamble skip."""
        df = generate_statement(SyntheticProfile(months=3, seed=21))
        path = write_csv(df, tmp_path / f"{style}.csv", bank_style=style)

        result = parse_csv(path)
        assert result.n_transactions == len(df), result.warnings

        parsed = result.transactions
        assert parsed["amount"].sum() == pytest.approx(df["amount"].sum(), rel=1e-9)
        assert (
            parsed["direction"].value_counts().to_dict()
            == df["direction"].value_counts().to_dict()
        )

    def test_round_trip_passes_the_balance_check(self, tmp_path):
        df = generate_statement(SyntheticProfile(months=3, seed=22))
        path = write_csv(df, tmp_path / "hdfc.csv", bank_style="HDFC")
        result = parse_csv(path)
        assert not any("Balance check failed" in w for w in result.warnings), result.warnings

    def test_narrations_survive_the_round_trip(self, tmp_path):
        df = generate_statement(SyntheticProfile(months=2, seed=23))
        path = write_csv(df, tmp_path / "hdfc.csv", bank_style="HDFC")
        parsed = parse_csv(path).transactions
        assert set(df["narration"]) <= set(parsed["narration"])

    def test_dates_survive_the_round_trip(self, tmp_path):
        df = generate_statement(SyntheticProfile(months=2, seed=24))
        path = write_csv(df, tmp_path / "hdfc.csv", bank_style="HDFC")
        parsed = parse_csv(path).transactions
        assert parsed["date"].min() == df["date"].min()
        assert parsed["date"].max() == df["date"].max()

    def test_reupload_is_deduplicated(self, tmp_path):
        """The same statement uploaded twice must still yield one copy."""
        from fincat.parsing.loader import load_many

        df = generate_statement(SyntheticProfile(months=2, seed=25))
        first = write_csv(df, tmp_path / "a.csv", bank_style="HDFC")
        second = write_csv(df, tmp_path / "b.csv", bank_style="SBI")
        merged, _, _ = load_many([first, second])
        assert len(merged) == len(df)
