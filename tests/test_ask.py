"""Tests for the natural-language question answering.

Two things are being tested, and the second matters more than the first.

The first is that a question that can be read returns the right number. These
assert exact figures against a small hand-built frame, so a wrong answer is a
failing test rather than a plausible-looking total.

The second is that a question that cannot be read is *refused*. A system that
answers everything will answer a misreading with a confident number, and the
person asking has no way to tell. Refusing is the behaviour that makes the
answers trustworthy, so it is tested as carefully as the answers.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fincat.ask.query import (
    AVERAGE,
    BREAKDOWN,
    COUNT,
    LARGEST,
    TOTAL,
    ask,
    parse_question,
)
from fincat.schema import CREDIT, DEBIT

TODAY = pd.Timestamp("2026-12-21")


@pytest.fixture
def frame() -> pd.DataFrame:
    """A small frame with known totals.

    November: groceries 1000 + 1500, food 500, rent 18000, investment 5000.
    October: groceries 800, food 2000.
    """
    rows = [
        ("2026-11-02", "BLINKIT", "Groceries", 1000.0, DEBIT),
        ("2026-11-14", "BLINKIT", "Groceries", 1500.0, DEBIT),
        ("2026-11-09", "SWIGGY", "Food & dining", 500.0, DEBIT),
        ("2026-11-03", "NOBROKER", "Rent & housing", 18000.0, DEBIT),
        ("2026-11-10", "ZERODHA", "Investments", 5000.0, DEBIT),
        ("2026-11-01", "SALARY", "Income", 90000.0, CREDIT),
        ("2026-10-05", "BLINKIT", "Groceries", 800.0, DEBIT),
        ("2026-10-18", "SWIGGY", "Food & dining", 2000.0, DEBIT),
    ]
    return pd.DataFrame(
        [
            {
                "txn_id": f"t{i}",
                "date": pd.Timestamp(date),
                "narration": f"UPI-{merchant}",
                "merchant": merchant,
                "category": category,
                "amount": amount,
                "direction": direction,
            }
            for i, (date, merchant, category, amount, direction) in enumerate(rows)
        ]
    )


class TestParsing:
    @pytest.mark.parametrize(
        ("question", "metric"),
        [
            ("how much did I spend on food last month", TOTAL),
            ("what did I pay Swiggy in November", TOTAL),
            ("how many transactions last month", COUNT),
            ("what do I usually spend on groceries", AVERAGE),
            ("what was my largest transaction last month", LARGEST),
            ("break down my spending last month", BREAKDOWN),
        ],
    )
    def test_metric_is_recognised(self, question, metric):
        assert parse_question(question, today=TODAY).metric == metric

    def test_relative_month(self):
        parsed = parse_question("spending last month", today=TODAY)
        assert parsed.start == pd.Timestamp("2026-11-01")
        assert parsed.end == pd.Timestamp("2026-11-30")

    def test_named_month_without_a_year_uses_the_current_year(self):
        parsed = parse_question("spending in November", today=TODAY)
        assert parsed.start == pd.Timestamp("2026-11-01")

    def test_a_month_still_ahead_means_last_year(self):
        # Asked in March, "December" is the December that happened, not the one
        # nine months away.
        parsed = parse_question("spending in December", today=pd.Timestamp("2026-03-10"))
        assert parsed.start == pd.Timestamp("2025-12-01")

    def test_an_explicit_year_is_respected(self):
        parsed = parse_question("spending in November 2025", today=TODAY)
        assert parsed.start == pd.Timestamp("2025-11-01")

    def test_rolling_day_window(self):
        parsed = parse_question("how many transactions in the last 30 days", today=TODAY)
        assert parsed.start == TODAY - pd.Timedelta(days=30)

    def test_rolling_month_window(self):
        parsed = parse_question("spending over the last 3 months", today=TODAY)
        assert parsed.start == pd.Timestamp("2026-10-01")

    def test_category_synonyms(self):
        assert parse_question("spend on food last month", today=TODAY).category == "Food & dining"
        assert parse_question("spend on rent last month", today=TODAY).category == "Rent & housing"
        assert parse_question("my emi last month", today=TODAY).category == "EMI & loans"

    def test_income_questions_look_at_credits(self):
        assert parse_question("how much did I earn last month", today=TODAY).direction == CREDIT

    def test_spending_questions_look_at_debits(self):
        assert parse_question("how much did I spend last month", today=TODAY).direction == DEBIT


class TestAnswers:
    def test_category_total_for_a_month(self, frame):
        answer = ask(frame, "how much did I spend on groceries last month", today=TODAY)
        assert answer.understood
        assert answer.value == pytest.approx(2500.0)
        assert answer.n == 2

    def test_merchant_total_for_a_month(self, frame):
        answer = ask(frame, "what did I pay Swiggy in November", today=TODAY)
        assert answer.value == pytest.approx(500.0)

    def test_count(self, frame):
        answer = ask(frame, "how many transactions last month", today=TODAY)
        # Five debits in November, of which the investment is not consumption.
        assert answer.value == pytest.approx(4.0)

    def test_average(self, frame):
        answer = ask(frame, "what do I usually spend on groceries", today=TODAY)
        assert answer.value == pytest.approx(1100.0)  # (1000 + 1500 + 800) / 3

    def test_largest(self, frame):
        answer = ask(frame, "what was my largest transaction last month", today=TODAY)
        assert answer.value == pytest.approx(18000.0)
        assert "NOBROKER" in answer.text

    def test_income(self, frame):
        answer = ask(frame, "how much did I earn last month", today=TODAY)
        assert answer.value == pytest.approx(90000.0)
        assert "received" in answer.text

    def test_breakdown_returns_a_table(self, frame):
        answer = ask(frame, "break down my spending last month", today=TODAY)
        assert answer.table is not None
        assert "Rent & housing" in set(answer.table["Category"])
        # Groceries 2500 + food 500 + rent 18000; the investment is not spending.
        assert answer.value == pytest.approx(21000.0)

    def test_nothing_matched_is_zero_not_an_error(self, frame):
        answer = ask(frame, "how much did I spend on education last month", today=TODAY)
        assert answer.value == 0.0
        assert "Nothing" in answer.text

    def test_the_answer_carries_the_rows_it_came_from(self, frame):
        answer = ask(frame, "how much did I spend on groceries last month", today=TODAY)
        # The listing is how the number gets checked; an answer without it asks
        # to be taken on trust.
        assert answer.table is not None
        assert len(answer.table) == 2

    def test_the_answer_shows_its_query(self, frame):
        answer = ask(frame, "how much did I spend on groceries last month", today=TODAY)
        assert "Groceries" in answer.query
        assert "2026-11-01" in answer.query


class TestSpendMeansConsumption:
    def test_investments_are_not_spending(self, frame):
        answer = ask(frame, "how much did I spend last month", today=TODAY)
        # 1000 + 1500 + 500 + 18000, with the 5000 investment excluded.
        assert answer.value == pytest.approx(21000.0)

    def test_but_asking_about_investments_answers_about_investments(self, frame):
        answer = ask(frame, "how much did I put into investments last month", today=TODAY)
        assert answer.value == pytest.approx(5000.0)


class TestRefusal:
    @pytest.mark.parametrize(
        "question",
        [
            "what is the meaning of life",
            "hello",
            "should I buy a house",
            "am I doing well financially",
        ],
    )
    def test_an_unreadable_question_is_refused(self, frame, question):
        answer = ask(frame, question, today=TODAY)
        assert not answer.understood
        # No number, because any number here would be invented.
        assert answer.value is None

    def test_a_refusal_says_what_does_work(self, frame):
        answer = ask(frame, "what is the meaning of life", today=TODAY)
        assert "category" in answer.text
        assert "merchant" in answer.text

    def test_an_empty_question_is_refused(self, frame):
        assert not ask(frame, "   ", today=TODAY).understood

    def test_an_empty_frame_is_refused_rather_than_answered_as_zero(self):
        answer = ask(pd.DataFrame(), "how much did I spend last month", today=TODAY)
        # Zero would be a lie: there is no data, which is not the same as no
        # spending.
        assert not answer.understood
        assert answer.value is None
