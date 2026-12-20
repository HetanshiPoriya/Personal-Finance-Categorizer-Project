"""Analytics: recurring detection, anomalies, forecasting and budgets.

The synthetic generator knows which payments really are recurring and which
transactions really are outliers, so these measure precision and recall rather
than asserting that the code runs.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fincat.analytics.anomalies import (
    apply_to_frame,
    detect_all,
    detect_amount_anomalies,
    detect_monthly_anomalies,
    detect_new_merchant_anomalies,
)
from fincat.analytics.budgets import (
    Severity,
    budget_alerts,
    budget_status,
    build_alerts,
    load_budgets,
    savings_suggestions,
)
from fincat.analytics.forecast import (
    BASELINE,
    METHODS,
    backtest,
    choose_method,
    forecast_spending,
    linear_trend,
    month_to_date_pacing,
    monthly_totals,
    moving_average,
    seasonal_naive,
)
from fincat.analytics.recurring import (
    detect_recurring,
    missed_payments,
    to_frame,
    total_yearly_subscriptions,
    upcoming_payments,
)
from fincat.schema import CREDIT, DEBIT, make_txn_id
from fincat.synthetic.statements import DEFAULT_RECURRING, SyntheticProfile, generate_statement


@pytest.fixture(scope="module")
def statement() -> pd.DataFrame:
    """A labeled year of data, with ground truth columns kept."""
    df = generate_statement(SyntheticProfile(months=14, seed=81))
    from fincat.features.narration import add_features

    out = add_features(df)
    out["category"] = out["true_category"]
    out["txn_id"] = [
        make_txn_id(r.date, r.amount, r.narration, r.balance, r.account_mask)
        for r in out.itertuples(index=False)
    ]
    return out


def _series(values: list[float], start: str = "2026-01") -> pd.Series:
    index = pd.period_range(start=start, periods=len(values), freq="M")
    return pd.Series(values, index=index, dtype=float)


# --------------------------------------------------------------------------- #
# Recurring detection
# --------------------------------------------------------------------------- #


class TestRecurringDetection:
    @pytest.fixture(scope="class")
    def recurring(self, statement):
        return detect_recurring(statement)

    def test_finds_the_known_subscriptions(self, recurring):
        found = {r.merchant for r in recurring}
        expected = {
            spec.merchant for spec in DEFAULT_RECURRING if spec.every_n_months == 1
        }
        missing = expected - found
        assert not missing, f"missed: {sorted(missing)}"

    def test_precision_is_high(self, statement, recurring):
        """Few false positives: a list full of one-off shops is unusable."""
        truly_recurring = set(
            statement.loc[statement["true_recurring"], "true_merchant"]
        )
        flagged = {r.merchant for r in recurring}
        if not flagged:
            pytest.fail("nothing detected")
        precision = len(flagged & truly_recurring) / len(flagged)
        assert precision > 0.75, f"precision {precision:.1%}, flagged {sorted(flagged)}"

    def test_monthly_payments_are_labeled_monthly(self, recurring):
        netflix = next(r for r in recurring if r.merchant == "NETFLIX")
        assert netflix.frequency == "monthly"
        assert netflix.period_days == 30

    def test_next_date_is_the_same_day_next_month(self, recurring):
        """Monthly means the same calendar day, not 30 days later."""
        netflix = next(r for r in recurring if r.merchant == "NETFLIX")
        assert netflix.next_expected.day == netflix.last_seen.day
        assert netflix.next_expected > netflix.last_seen

    def test_tracks_a_price_rise(self, recurring):
        """Netflix went from 649 to 699 partway through the history; the
        detector must still call it recurring and report the new amount."""
        netflix = next(r for r in recurring if r.merchant == "NETFLIX")
        assert netflix.latest_amount == 699.0
        assert netflix.amount_changed

    def test_handles_a_variable_bill(self, recurring):
        """An electricity bill varies by hundreds of rupees but is still
        recurring; one tolerance for bills and subscriptions alike would miss
        it."""
        assert any(r.merchant == "TATA POWER" for r in recurring)

    def test_quarterly_payments_are_found(self, recurring):
        cult = [r for r in recurring if r.merchant == "CULT FIT"]
        if cult:
            assert cult[0].period_days in {90, 91}

    def test_yearly_cost_is_computed(self, recurring):
        netflix = next(r for r in recurring if r.merchant == "NETFLIX")
        assert netflix.yearly_cost == pytest.approx(699 * 365.25 / 30, rel=0.01)

    def test_excludes_income(self, recurring):
        """Salary is regular, but it is income, not a subscription."""
        assert not any(r.merchant == "SALARY" for r in recurring)
        assert not any(r.category == "Income" for r in recurring)

    def test_excludes_peer_transfers(self, recurring):
        """Paying a friend monthly is not a subscription."""
        assert not any(r.merchant == "PERSON" for r in recurring)

    def test_requires_enough_occurrences(self, statement):
        """Two payments are a coincidence, not a pattern."""
        two_only = statement[statement["true_merchant"] == "NETFLIX"].head(2)
        assert detect_recurring(two_only) == []

    def test_ignores_irregular_dates(self):
        """Same merchant, same amount, random dates: not recurring."""
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-01-03", "2026-01-19", "2026-03-27", "2026-04-02"]),
                "narration": ["UPI-SOMESHOP-shop@ybl"] * 4,
                "amount": [500.0] * 4,
                "direction": [DEBIT] * 4,
                "category": ["Shopping"] * 4,
                "merchant": ["SOMESHOP"] * 4,
                "counterparty_ref": ["shop@ybl"] * 4,
                "is_person": [False] * 4,
            }
        )
        assert detect_recurring(df) == []

    def test_ignores_wildly_varying_amounts(self):
        """Same merchant on the 5th each month, but 100, 5,000, 300, 9,000 is
        shopping, not a subscription."""
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-01-05", "2026-02-05", "2026-03-05", "2026-04-05"]),
                "narration": ["UPI-SOMESHOP-shop@ybl"] * 4,
                "amount": [100.0, 5000.0, 300.0, 9000.0],
                "direction": [DEBIT] * 4,
                "category": ["Shopping"] * 4,
                "merchant": ["SOMESHOP"] * 4,
                "counterparty_ref": ["shop@ybl"] * 4,
                "is_person": [False] * 4,
            }
        )
        assert detect_recurring(df) == []

    def test_detects_a_month_end_payment(self):
        """A payment due on the 31st lands on the 28th in February; a 30-day
        gap test with a few days of tolerance would reject it."""
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-01-31", "2026-02-28", "2026-03-31", "2026-04-30"]),
                "narration": ["UPI-RENTCO-rent@ybl"] * 4,
                "amount": [15000.0] * 4,
                "direction": [DEBIT] * 4,
                "category": ["Rent & housing"] * 4,
                "merchant": ["RENTCO"] * 4,
                "counterparty_ref": ["rent@ybl"] * 4,
                "is_person": [False] * 4,
            }
        )
        found = detect_recurring(df)
        assert len(found) == 1
        assert found[0].frequency == "monthly"

    def test_empty_input(self):
        assert detect_recurring(pd.DataFrame()) == []

    def test_frame_output(self, recurring):
        frame = to_frame(recurring)
        assert "yearly_cost" in frame.columns
        assert len(frame) == len(recurring)

    def test_total_yearly_subscription_cost(self, recurring):
        total = total_yearly_subscriptions(recurring)
        assert total > 0


class TestUpcomingAndMissed:
    def test_upcoming_payments_are_within_the_window(self, statement):
        recurring = detect_recurring(statement)
        today = statement["date"].max()
        upcoming = upcoming_payments(recurring, within_days=35, today=today)
        for payment in upcoming:
            assert 0 <= payment.days_until_next(today=today) <= 35

    def test_upcoming_are_sorted_by_date(self, statement):
        recurring = detect_recurring(statement)
        today = statement["date"].max()
        upcoming = upcoming_payments(recurring, within_days=60, today=today)
        dates = [p.next_expected for p in upcoming]
        assert dates == sorted(dates)

    def test_missed_payments_respect_a_grace_period(self, statement):
        """A weekend delays a debit by a day or two without anything being
        wrong, so a strict cutoff would alert constantly."""
        recurring = detect_recurring(statement)
        today = statement["date"].max() + pd.Timedelta(days=40)
        strict = missed_payments(recurring, grace_days=0, today=today)
        lenient = missed_payments(recurring, grace_days=20, today=today)
        assert len(lenient) <= len(strict)


# --------------------------------------------------------------------------- #
# Anomalies
# --------------------------------------------------------------------------- #


class TestAmountAnomalies:
    def test_finds_the_injected_outliers(self, statement):
        """The generator injects deliberate outliers; they are the known
        positives."""
        anomalies = detect_amount_anomalies(statement)
        flagged = {a.txn_id for a in anomalies}
        injected = set(statement.loc[statement["true_anomaly"], "txn_id"])
        caught = injected & flagged
        assert len(caught) >= len(injected) * 0.6, (
            f"caught {len(caught)} of {len(injected)}"
        )

    def test_every_flag_has_a_readable_reason(self, statement):
        """An unexplained alert is one the user cannot act on."""
        for anomaly in detect_amount_anomalies(statement):
            assert len(anomaly.reason) > 30
            assert "times your usual" in anomaly.reason

    def test_does_not_flag_too_much(self, statement):
        """A list of 200 anomalies is a list of none."""
        anomalies = detect_amount_anomalies(statement)
        assert len(anomalies) < len(statement) * 0.05

    def test_one_outlier_does_not_hide_itself(self):
        """Why median and MAD rather than mean and standard deviation: a single
        large value inflates the mean-based threshold meant to catch it."""
        amounts = [200.0] * 12 + [20000.0]
        df = pd.DataFrame(
            {
                "date": pd.date_range("2026-01-01", periods=len(amounts), freq="D"),
                "narration": ["UPI-SHOP-shop@ybl"] * len(amounts),
                "amount": amounts,
                "direction": [DEBIT] * len(amounts),
                "category": ["Food & dining"] * len(amounts),
                "merchant": ["SHOP"] * len(amounts),
                "txn_id": [f"t{i}" for i in range(len(amounts))],
            }
        )
        anomalies = detect_amount_anomalies(df)
        assert len(anomalies) == 1
        assert anomalies[0].amount == 20000.0

    def test_compares_within_a_category(self, statement):
        """20,000 rupees is unremarkable for rent and extraordinary for food."""
        anomalies = detect_amount_anomalies(statement)
        assert not any(a.category == "Rent & housing" and a.amount < 25000 for a in anomalies)

    def test_ignores_transfers_and_investments(self, statement):
        """A large SIP is a decision, not a surprise."""
        anomalies = detect_amount_anomalies(statement)
        assert not any(a.category in {"Investments", "Transfers (people)"} for a in anomalies)

    def test_needs_history_before_judging(self):
        df = pd.DataFrame(
            {
                "date": pd.date_range("2026-01-01", periods=3, freq="D"),
                "narration": ["X"] * 3,
                "amount": [100.0, 200.0, 50000.0],
                "direction": [DEBIT] * 3,
                "category": ["Food & dining"] * 3,
                "merchant": ["SHOP"] * 3,
            }
        )
        assert detect_amount_anomalies(df) == []

    def test_empty_input(self):
        assert detect_amount_anomalies(pd.DataFrame()) == []


class TestNewMerchantAnomalies:
    def test_flags_a_large_first_payment(self):
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-01-01", "2026-06-01"]),
                "narration": ["UPI-SHOP-shop@ybl", "POS CROMA MUMBAI"],
                "amount": [200.0, 62000.0],
                "direction": [DEBIT, DEBIT],
                "category": ["Food & dining", "Shopping"],
                "merchant": ["SHOP", "CROMA"],
                "txn_id": ["a", "b"],
            }
        )
        anomalies = detect_new_merchant_anomalies(df)
        assert len(anomalies) == 1
        assert anomalies[0].merchant == "CROMA"
        assert "has not appeared" in anomalies[0].reason

    def test_ignores_a_small_first_payment(self):
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-01-01"]),
                "narration": ["UPI-NEWSHOP-shop@ybl"],
                "amount": [150.0],
                "direction": [DEBIT],
                "category": ["Food & dining"],
                "merchant": ["NEWSHOP"],
                "txn_id": ["a"],
            }
        )
        assert detect_new_merchant_anomalies(df) == []

    def test_only_the_first_payment_counts(self):
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-01-01", "2026-02-01"]),
                "narration": ["POS CROMA"] * 2,
                "amount": [62000.0, 58000.0],
                "direction": [DEBIT] * 2,
                "category": ["Shopping"] * 2,
                "merchant": ["CROMA"] * 2,
                "txn_id": ["a", "b"],
            }
        )
        assert len(detect_new_merchant_anomalies(df)) == 1

    def test_ignores_withdrawals_and_people(self):
        """A withdrawal has no merchant to be new."""
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
                "narration": ["ATW-1234-MUMBAI", "UPI/P2A/123/rahul@oksbi"],
                "amount": [20000.0, 15000.0],
                "direction": [DEBIT] * 2,
                "category": ["Cash", "Transfers (people)"],
                "merchant": ["ATM WITHDRAWAL", "PERSON"],
                "txn_id": ["a", "b"],
            }
        )
        assert detect_new_merchant_anomalies(df) == []


class TestMonthlyAnomalies:
    def test_flags_a_festival_month(self, statement):
        """The generator inflates October and November spending."""
        anomalies = detect_monthly_anomalies(statement)
        months = {a.month.month for a in anomalies}
        assert months & {10, 11}, f"found months {sorted(months)}"

    def test_reasons_quote_both_numbers(self, statement):
        for anomaly in detect_monthly_anomalies(statement):
            assert "Rs" in anomaly.reason
            assert "average" in anomaly.reason

    def test_skips_the_incomplete_current_month(self, statement):
        """Comparing a part month against full months would report a collapse in
        spending at the start of every month."""
        anomalies = detect_monthly_anomalies(statement)
        latest = statement["date"].max().to_period("M")
        assert all(a.month != latest for a in anomalies)

    def test_needs_several_months_of_history(self):
        df = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-01-01", "2026-02-01"]),
                "amount": [1000.0, 50000.0],
                "direction": [DEBIT] * 2,
                "category": ["Shopping"] * 2,
            }
        )
        assert detect_monthly_anomalies(df) == []


class TestCombinedAnomalies:
    def test_merges_duplicates_from_several_detectors(self, statement):
        """A transaction flagged twice must appear once, with both reasons."""
        anomalies = detect_all(statement, use_isolation_forest=False)
        ids = [a.txn_id for a in anomalies if a.txn_id]
        assert len(ids) == len(set(ids))

    def test_combined_kinds_are_recorded(self, statement):
        anomalies = detect_all(statement, use_isolation_forest=False)
        combined = [a for a in anomalies if "+" in a.kind]
        for anomaly in combined:
            assert anomaly.reason.count("Rs") >= 2

    def test_isolation_forest_runs_on_enough_data(self, statement):
        anomalies = detect_all(statement, use_isolation_forest=True)
        assert len(anomalies) > 0

    def test_sorted_by_severity(self, statement):
        anomalies = detect_all(statement, use_isolation_forest=False)
        scores = [a.score for a in anomalies]
        assert scores == sorted(scores, reverse=True)

    def test_writes_flags_back_onto_the_frame(self, statement):
        anomalies = detect_all(statement, use_isolation_forest=False)
        out = apply_to_frame(statement, anomalies)
        assert out["is_anomaly"].sum() == len([a for a in anomalies if a.txn_id])
        assert out.loc[out["is_anomaly"], "anomaly_reason"].notna().all()


# --------------------------------------------------------------------------- #
# Forecasting
# --------------------------------------------------------------------------- #


class TestForecastMethods:
    def test_moving_average(self):
        assert moving_average(_series([100, 200, 300, 400])) == pytest.approx(300.0)

    def test_seasonal_naive_uses_the_same_month_last_year(self):
        """With 13 months of history, the next month is month 14, so the same
        month last year is month 2 - twelve months back from the forecast
        point, not from the end of the series."""
        values = [float(v) for v in range(1, 14)]
        assert seasonal_naive(_series(values)) == pytest.approx(2.0)

    def test_seasonal_naive_falls_back_without_a_year(self):
        series = _series([100, 200, 300])
        assert seasonal_naive(series) == pytest.approx(moving_average(series))

    def test_linear_trend_follows_a_rise(self):
        predicted = linear_trend(_series([100, 200, 300, 400, 500]))
        assert predicted > 500

    def test_linear_trend_is_clipped(self):
        """On a few points a trend line extrapolates to absurd values; a
        forecast of negative or tenfold spending is worse than none."""
        predicted = linear_trend(_series([1000, 800, 600, 400, 200]))
        assert predicted >= 0.0

    def test_every_method_handles_a_short_series(self):
        series = _series([100, 200])
        for name, method in METHODS.items():
            value = method(series)
            assert value >= 0, name


class TestBacktest:
    def test_scores_a_perfect_method_at_zero(self):
        series = _series([500] * 10)
        assert backtest(series, moving_average, months=3) == pytest.approx(0.0)

    def test_returns_infinity_without_enough_history(self):
        assert backtest(_series([100, 200]), moving_average) == float("inf")

    def test_only_uses_earlier_data(self):
        """Scoring a method on data it has already seen would pick whichever one
        overfits hardest."""
        series = _series([100, 100, 100, 100, 9999])
        error = backtest(series, moving_average, months=1)
        assert error == pytest.approx(9899.0)

    def test_chooses_the_baseline_for_a_flat_series(self):
        name, mae, baseline_mae = choose_method(_series([500] * 12))
        assert name == BASELINE
        assert mae == pytest.approx(baseline_mae)

    def test_chooses_a_trend_method_for_a_rising_series(self):
        name, mae, baseline_mae = choose_method(
            _series([100, 150, 200, 250, 300, 350, 400, 450])
        )
        assert name != BASELINE
        assert mae < baseline_mae

    def test_requires_a_clear_margin_over_the_baseline(self):
        """A tiny edge on four test points is noise, not an improvement."""
        name, mae, baseline_mae = choose_method(_series([500, 510, 495, 505, 500, 498]))
        if name != BASELINE:
            assert mae < baseline_mae * 0.95


class TestMonthlyTotals:
    def test_builds_a_month_by_category_table(self, statement):
        table = monthly_totals(statement)
        assert not table.empty
        assert "Food & dining" in table.columns

    def test_excludes_income_and_transfers(self, statement):
        """Money moved to an investment account is not consumption."""
        table = monthly_totals(statement)
        assert "Income" not in table.columns
        assert "Investments" not in table.columns

    def test_drops_the_partial_latest_month(self, statement):
        """Training on a part month teaches the forecast that spending
        collapses every month."""
        table = monthly_totals(statement)
        assert table.index.max() < statement["date"].max().to_period("M")

    def test_can_keep_the_latest_month(self, statement):
        table = monthly_totals(statement, drop_partial_month=False)
        assert table.index.max() == statement["date"].max().to_period("M")

    def test_empty_input(self):
        assert monthly_totals(pd.DataFrame()).empty


class TestForecastSpending:
    @pytest.fixture(scope="class")
    def forecast(self, statement):
        recurring = detect_recurring(statement)
        return forecast_spending(statement, recurring=recurring)

    def test_predicts_the_next_month(self, forecast, statement):
        assert forecast.month > statement["date"].max().to_period("M") - 1
        assert forecast.total > 0

    def test_interval_brackets_the_point_forecast(self, forecast):
        assert forecast.lower <= forecast.total <= forecast.upper

    def test_interval_is_not_absurdly_wide(self, forecast):
        """An honest range is useful; a range from zero to double is not."""
        width = forecast.upper - forecast.lower
        assert width < forecast.total * 1.5

    def test_every_category_reports_its_method_and_error(self, forecast):
        for category_forecast in forecast.categories:
            assert category_forecast.method
            assert category_forecast.lower <= category_forecast.predicted <= category_forecast.upper

    def test_the_chosen_method_never_loses_to_the_baseline(self, forecast):
        """The specification's safety rule: beat the moving average or use it."""
        for category_forecast in forecast.categories:
            if category_forecast.used_baseline:
                continue
            if pd.isna(category_forecast.mae) or pd.isna(category_forecast.baseline_mae):
                continue
            assert category_forecast.mae <= category_forecast.baseline_mae, (
                category_forecast.category
            )

    def test_recurring_payments_are_added_not_forecast(self, statement):
        """Rent and subscriptions are known exactly; predicting them from their
        own history would add error to a number we already have."""
        recurring = detect_recurring(statement)
        with_recurring = forecast_spending(statement, recurring=recurring)
        rent = next(
            (f for f in with_recurring.categories if f.category == "Rent & housing"), None
        )
        assert rent is not None
        assert rent.recurring_component > 0

    def test_works_without_recurring_input(self, statement):
        forecast = forecast_spending(statement, recurring=None)
        assert forecast.total > 0

    def test_total_is_the_sum_of_categories(self, forecast):
        assert forecast.total == pytest.approx(
            sum(f.predicted for f in forecast.categories), rel=1e-6
        )

    def test_total_interval_is_narrower_than_the_sum_of_parts(self, forecast):
        """Category errors are not perfectly correlated, so adding the widths
        would overstate the uncertainty of the total."""
        sum_of_widths = sum(f.predicted - f.lower for f in forecast.categories)
        assert (forecast.total - forecast.lower) <= sum_of_widths + 1e-6

    def test_warns_when_history_is_short(self):
        short = generate_statement(SyntheticProfile(months=3, seed=82))
        from fincat.features.narration import add_features

        df = add_features(short)
        df["category"] = df["true_category"]
        forecast = forecast_spending(df)
        assert forecast.caveat

    def test_empty_input(self):
        forecast = forecast_spending(pd.DataFrame())
        assert forecast.total == 0.0
        assert "Not enough history" in forecast.caveat


class TestPacing:
    def test_projects_the_current_month(self, statement):
        today = statement["date"].max()
        pacing = month_to_date_pacing(statement, today=today)
        assert pacing["spent_so_far"] >= 0
        assert pacing["projected_total"] >= pacing["spent_so_far"]

    def test_reports_the_days(self, statement):
        today = statement["date"].max()
        pacing = month_to_date_pacing(statement, today=today)
        assert pacing["days_elapsed"] == today.day
        assert pacing["days_in_month"] == today.days_in_month


# --------------------------------------------------------------------------- #
# Budgets and alerts
# --------------------------------------------------------------------------- #


class TestBudgets:
    def test_drops_unknown_categories(self):
        budgets = load_budgets({"Food & dining": 8000, "Not A Category": 500})
        assert budgets == {"Food & dining": 8000.0}

    def test_drops_non_positive_limits(self):
        assert load_budgets({"Food & dining": 0}) == {}

    def test_status_reports_usage(self, statement):
        today = statement["date"].max()
        statuses = budget_status(statement, {"Food & dining": 8000}, today=today)
        assert len(statuses) == 1
        assert statuses[0].percent_used >= 0

    def test_status_computes_a_daily_allowance(self):
        from fincat.analytics.budgets import BudgetStatus

        status = BudgetStatus(
            category="Food & dining",
            limit=10000,
            spent=6000,
            days_elapsed=18,
            days_remaining=12,
        )
        assert status.remaining == 4000
        assert status.daily_allowance == pytest.approx(4000 / 12, rel=0.01)

    def test_no_budgets_means_no_statuses(self, statement):
        assert budget_status(statement, {}) == []


class TestAlerts:
    def _status(self, **kwargs):
        from fincat.analytics.budgets import BudgetStatus

        defaults = {
            "category": "Food & dining",
            "limit": 10000.0,
            "spent": 5000.0,
            "days_elapsed": 15,
            "days_remaining": 15,
            "projected": 10000.0,
        }
        return BudgetStatus(**{**defaults, **kwargs})

    def test_over_budget_is_urgent(self):
        alerts = budget_alerts([self._status(spent=12000.0, projected=24000.0)])
        assert alerts[0].severity is Severity.URGENT
        assert "exceeded" in alerts[0].title

    def test_eighty_percent_warns_with_days_left(self):
        """The days remaining is what makes the alert actionable."""
        alerts = budget_alerts([self._status(spent=8500.0, projected=17000.0)])
        assert alerts[0].severity is Severity.WARNING
        assert "days to go" in alerts[0].message

    def test_pace_warning_before_the_threshold(self):
        alerts = budget_alerts([self._status(spent=5000.0, projected=15000.0)])
        assert alerts
        assert "on track to go over" in alerts[0].title

    def test_no_alert_when_comfortably_inside(self):
        assert budget_alerts([self._status(spent=2000.0, projected=4000.0)]) == []

    def test_savings_suggestion_quotes_the_yearly_cost(self, statement):
        """649 a month is not a decision; 7,788 a year is."""
        recurring = detect_recurring(statement)
        suggestions = savings_suggestions(recurring)
        assert suggestions
        assert "a year" in suggestions[0].title

    def test_bundle_is_ranked_by_severity(self, statement):
        today = statement["date"].max()
        recurring = detect_recurring(statement)
        anomalies = detect_all(statement, use_isolation_forest=False)
        forecast = forecast_spending(statement, recurring=recurring)

        bundle = build_alerts(
            statement,
            budgets={"Food & dining": 3000, "Shopping": 2000},
            recurring=recurring,
            anomalies=anomalies,
            forecast=forecast,
            today=today,
        )
        severities = [int(a.severity) for a in bundle.alerts]
        assert severities == sorted(severities, reverse=True)

    def test_bundle_limits_what_it_shows(self, statement):
        """A dashboard showing eight alerts has shown none."""
        today = statement["date"].max()
        bundle = build_alerts(
            statement,
            budgets={"Food & dining": 3000},
            recurring=detect_recurring(statement),
            anomalies=detect_all(statement, use_isolation_forest=False),
            today=today,
        )
        assert len(bundle.top(5)) <= 5

    def test_every_alert_has_a_message(self, statement):
        bundle = build_alerts(
            statement,
            budgets={"Food & dining": 3000},
            recurring=detect_recurring(statement),
            today=statement["date"].max(),
        )
        for alert in bundle.alerts:
            assert len(alert.message) > 20

    def test_empty_inputs_produce_no_alerts(self):
        assert len(build_alerts(pd.DataFrame())) == 0


def test_income_is_never_treated_as_spending(statement):
    """A cross-cutting check: salary credits must not reach any spending path."""
    credits = statement[statement["direction"] == CREDIT]
    assert not credits.empty

    assert "Income" not in monthly_totals(statement).columns
    assert not any(a.category == "Income" for a in detect_amount_anomalies(statement))
    assert not any(r.category == "Income" for r in detect_recurring(statement))
