"""Tests for the monthly PDF report.

A PDF cannot be asserted on visually, so these check the two things that can go
wrong silently: the figures in the report must match the figures the rest of
the app computes from the same data, and every anomaly must carry its reason
into the document. A report whose totals drift away from the dashboard is worse
than no report, because it is the version that gets forwarded to someone else.

Text is read back out of the generated PDF with pdfplumber - the same library
the parsers use - so these also exercise the round trip.
"""

from __future__ import annotations

from io import BytesIO

import pandas as pd
import pdfplumber
import pytest

from fincat.analytics.anomalies import Anomaly
from fincat.analytics.budgets import budget_status
from fincat.analytics.forecast import SpendForecast
from fincat.analytics.recurring import RecurringPayment
from fincat.report.monthly import (
    ReportData,
    build_report,
    report_from_transactions,
    rupees,
)
from fincat.schema import CREDIT, DEBIT


def _text(destination) -> str:
    if isinstance(destination, BytesIO):
        destination.seek(0)
    with pdfplumber.open(destination) as pdf:
        return "\n".join((page.extract_text() or "") for page in pdf.pages)


@pytest.fixture
def frame() -> pd.DataFrame:
    """Two months with known totals.

    November: groceries 2500, food 500, rent 18000 - consumption 21000.
    October: groceries 800, food 2000 - consumption 2800.
    """
    rows = [
        ("2026-11-02", "BLINKIT", "Groceries", 1000.0, DEBIT),
        ("2026-11-14", "BLINKIT", "Groceries", 1500.0, DEBIT),
        ("2026-11-09", "SWIGGY", "Food & dining", 500.0, DEBIT),
        ("2026-11-03", "NOBROKER", "Rent & housing", 18000.0, DEBIT),
        ("2026-11-01", "SALARY", "Income", 90000.0, CREDIT),
        ("2026-10-05", "BLINKIT", "Groceries", 800.0, DEBIT),
        ("2026-10-18", "SWIGGY", "Food & dining", 2000.0, DEBIT),
    ]
    return pd.DataFrame(
        [
            {
                "txn_id": f"t{i}",
                "date": pd.Timestamp(date),
                "narration": f"UPI-{merchant}-x@bank",
                "merchant": merchant,
                "counterparty_ref": merchant,
                "category": category,
                "amount": amount,
                "direction": direction,
            }
            for i, (date, merchant, category, amount, direction) in enumerate(rows)
        ]
    )


@pytest.fixture
def data(frame) -> ReportData:
    return report_from_transactions(frame, month="2026-11")


class TestMonthSelection:
    def test_the_latest_complete_month_is_chosen_by_default(self, frame):
        # Today is well past both months in the fixture, so the latest is used.
        data = report_from_transactions(frame)
        assert data.month == pd.Period("2026-11")

    def test_the_current_month_is_not_chosen_by_default(self, frame):
        current = pd.Period(pd.Timestamp.today(), freq="M")
        extra = frame.copy()
        extra.loc[len(extra)] = {
            "txn_id": "now",
            "date": current.to_timestamp(),
            "narration": "UPI-BLINKIT-x@bank",
            "merchant": "BLINKIT",
            "counterparty_ref": "BLINKIT",
            "category": "Groceries",
            "amount": 100.0,
            "direction": DEBIT,
        }
        # A month that is only part-way through reads as a collapse in
        # spending next to a complete one.
        assert report_from_transactions(extra).month != current

    def test_an_explicit_month_is_respected(self, frame):
        assert report_from_transactions(frame, month="2026-10").month == pd.Period("2026-10")

    def test_no_dated_rows_is_an_error_not_an_empty_report(self):
        with pytest.raises(ValueError, match="No dated transactions"):
            report_from_transactions(pd.DataFrame({"date": [None], "amount": [1.0]}))


class TestContent:
    def test_the_report_is_a_readable_pdf(self, data, tmp_path):
        path = build_report(data, tmp_path / "report.pdf")
        assert path.is_file()
        assert path.stat().st_size > 1000
        assert "Spending report" in _text(path)

    def test_it_builds_into_a_buffer(self, data):
        buffer = build_report(data, BytesIO())
        assert "November 2026" in _text(buffer)

    def test_the_spend_total_matches_consumption(self, data):
        text = _text(build_report(data, BytesIO()))
        # 21,000, not 111,000: the salary is income, not spending.
        assert "Rs 21,000" in text

    def test_income_is_reported_separately(self, data):
        assert "Rs 90,000" in _text(build_report(data, BytesIO()))

    def test_categories_are_listed_with_their_totals(self, data):
        text = _text(build_report(data, BytesIO()))
        assert "Rent & housing" in text
        assert "Rs 18,000" in text

    def test_the_previous_month_comparison_is_included(self, data):
        text = _text(build_report(data, BytesIO()))
        # 21,000 against October's 2,800.
        assert "more than October" in text

    def test_top_merchants_are_listed(self, data):
        assert "NOBROKER" in _text(build_report(data, BytesIO()))

    def test_a_single_month_does_not_break_the_comparison(self, frame):
        october_only = frame[frame["date"].dt.to_period("M") == pd.Period("2026-10")]
        data = report_from_transactions(october_only, month="2026-10")
        text = _text(build_report(data, BytesIO()))
        assert "No previous month" in text


class TestAnomaliesCarryTheirReason:
    @pytest.fixture
    def with_anomaly(self, frame) -> ReportData:
        anomaly = Anomaly(
            txn_id="t3",
            date=pd.Timestamp("2026-11-03"),
            narration="UPI-NOBROKER-x@bank",
            merchant="NOBROKER",
            category="Rent & housing",
            amount=18000.0,
            kind="amount",
            reason="Rs 18,000 is 4.2x your usual Rent & housing payment.",
            score=4.2,
        )
        return report_from_transactions(frame, month="2026-11", anomalies=[anomaly])

    def test_the_reason_is_printed(self, with_anomaly):
        text = _text(build_report(with_anomaly, BytesIO()))
        # A flag without its reason is one the reader can only take on trust.
        assert "4.2x your usual" in text

    def test_an_anomaly_from_another_month_is_not_shown(self, frame):
        anomaly = Anomaly(
            txn_id="t5",
            date=pd.Timestamp("2026-10-05"),
            narration="UPI-BLINKIT-x@bank",
            merchant="BLINKIT",
            category="Groceries",
            amount=800.0,
            kind="amount",
            reason="October only reason",
            score=3.0,
        )
        data = report_from_transactions(frame, month="2026-11", anomalies=[anomaly])
        assert "October only reason" not in _text(build_report(data, BytesIO()))

    def test_no_anomalies_says_so_rather_than_omitting_the_section(self, data):
        text = _text(build_report(data, BytesIO()))
        assert "Nothing unusual this month" in text


class TestOptionalSections:
    def test_recurring_payments_and_their_yearly_cost(self, frame):
        payment = RecurringPayment(
            counterparty="NETFLIX",
            merchant="NETFLIX",
            category="Subscriptions & entertainment",
            period_days=30,
            frequency="monthly",
            typical_amount=649.0,
            latest_amount=699.0,
            occurrences=12,
            first_seen=pd.Timestamp("2026-01-05"),
            last_seen=pd.Timestamp("2026-12-05"),
            next_expected=pd.Timestamp("2027-01-05"),
            amount_changed=True,
        )
        data = report_from_transactions(frame, month="2026-11", recurring=[payment])
        text = _text(build_report(data, BytesIO()))
        assert "NETFLIX" in text
        # The yearly figure is the point: 699 a month is a number, 8,510 a year
        # is a decision.
        assert "Rs 8,510" in text
        assert "was Rs 649" in text

    def test_budgets_with_their_status(self, frame):
        statuses = budget_status(
            frame, {"Groceries": 2000.0}, today=pd.Timestamp("2026-11-30")
        )
        data = report_from_transactions(frame, month="2026-11", budgets=statuses)
        text = _text(build_report(data, BytesIO()))
        assert "Budgets" in text
        assert "Over by" in text

    def test_the_forecast_includes_its_range(self, frame):
        forecast = SpendForecast(
            month=pd.Period("2026-12"),
            total=22000.0,
            lower=18000.0,
            upper=26000.0,
        )
        data = report_from_transactions(frame, month="2026-11", forecast=forecast)
        text = _text(build_report(data, BytesIO()))
        assert "Rs 22,000" in text
        # A point forecast with no range invites being read as a promise.
        assert "Rs 18,000" in text
        assert "Rs 26,000" in text

    def test_sections_left_out_do_not_appear(self, data):
        text = _text(build_report(data, BytesIO()))
        assert "Recurring payments" not in text
        assert "Budgets" not in text


class TestFormatting:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (0, "Rs 0"),
            (1234.56, "Rs 1,235"),
            (100000, "Rs 100,000"),
            (-500, "Rs -500"),
            (None, "-"),
        ],
    )
    def test_rupees(self, value, expected):
        assert rupees(value) == expected

    def test_nan_is_a_dash_not_a_zero(self):
        assert rupees(float("nan")) == "-"

    def test_the_glyph_is_spelled_out(self, data):
        # The built-in PDF fonts have no rupee sign, and a report full of black
        # boxes is worse than one that writes Rs.
        assert "₹" not in _text(build_report(data, BytesIO()))
