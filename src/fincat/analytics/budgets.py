"""Budgets and alerts.

An alert is only worth showing if it tells the user something they can act on,
so each one states the number, the comparison and the time left. "Food budget
80% used" is not actionable; "Food: 80% used with 12 days left" is.

Alerts are ranked by urgency rather than listed in detection order, because a
dashboard that shows eight alerts has shown none.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import pandas as pd

from fincat.analytics.anomalies import Anomaly
from fincat.analytics.forecast import SpendForecast
from fincat.analytics.recurring import RecurringPayment
from fincat.config import load_categories, load_settings
from fincat.schema import DEBIT


class Severity(IntEnum):
    """How much attention an alert deserves. Higher sorts first."""

    INFO = 1
    WARNING = 2
    URGENT = 3


@dataclass
class Alert:
    """Something worth telling the user, with the reason built in."""

    title: str
    message: str
    severity: Severity
    #: "budget", "forecast", "recurring", "anomaly"
    kind: str
    category: str = ""
    amount: float = 0.0

    def __str__(self) -> str:  # pragma: no cover - display helper
        return f"[{self.severity.name}] {self.title}: {self.message}"


@dataclass
class BudgetStatus:
    """Where one category stands against its budget this month."""

    category: str
    limit: float
    spent: float
    days_elapsed: int
    days_remaining: int
    #: Projected month-end total at the current pace.
    projected: float = 0.0

    @property
    def percent_used(self) -> float:
        return round(100.0 * self.spent / self.limit, 1) if self.limit > 0 else 0.0

    @property
    def remaining(self) -> float:
        return round(self.limit - self.spent, 2)

    @property
    def is_over(self) -> bool:
        return self.spent > self.limit

    @property
    def projected_over(self) -> bool:
        return self.projected > self.limit

    @property
    def daily_allowance(self) -> float:
        """What is left to spend per remaining day to stay inside the budget."""
        if self.days_remaining <= 0:
            return 0.0
        return round(max(0.0, self.remaining) / self.days_remaining, 2)


def load_budgets(budgets: dict[str, float] | None = None) -> dict[str, float]:
    """Validate a budget mapping, dropping unknown categories."""
    if not budgets:
        return {}
    categories = load_categories()
    return {
        name: float(limit)
        for name, limit in budgets.items()
        if categories.get(name) and float(limit) > 0
    }


def budget_status(
    df: pd.DataFrame,
    budgets: dict[str, float],
    *,
    today: pd.Timestamp | None = None,
) -> list[BudgetStatus]:
    """Where each budgeted category stands this month."""
    budgets = load_budgets(budgets)
    if not budgets:
        return []

    today = (today or pd.Timestamp.today()).normalize()
    days_in_month = int(today.days_in_month)
    days_elapsed = int(today.day)
    days_remaining = days_in_month - days_elapsed

    work = df.copy()
    if not work.empty:
        if "direction" in work.columns:
            work = work[work["direction"] == DEBIT]
        work["date"] = pd.to_datetime(work["date"], errors="coerce")
        work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
        work = work.dropna(subset=["date", "amount"])
        current = pd.Period(today, freq="M")
        work = work[work["date"].dt.to_period("M") == current]

    spent_by_category = (
        work.groupby("category")["amount"].sum().to_dict()
        if not work.empty and "category" in work.columns
        else {}
    )

    statuses: list[BudgetStatus] = []
    for category, limit in budgets.items():
        spent = float(spent_by_category.get(category, 0.0))
        daily_rate = spent / days_elapsed if days_elapsed else 0.0
        statuses.append(
            BudgetStatus(
                category=category,
                limit=limit,
                spent=round(spent, 2),
                days_elapsed=days_elapsed,
                days_remaining=days_remaining,
                projected=round(daily_rate * days_in_month, 2),
            )
        )

    return sorted(statuses, key=lambda s: s.percent_used, reverse=True)


def budget_alerts(
    statuses: list[BudgetStatus],
    *,
    alert_at_percent: float | None = None,
) -> list[Alert]:
    """Alerts for budgets that are used up, or heading that way."""
    if alert_at_percent is None:
        alert_at_percent = float(load_settings().get("budgets.alert_at_percent", 80))

    alerts: list[Alert] = []
    for status in statuses:
        if status.is_over:
            alerts.append(
                Alert(
                    title=f"{status.category} budget exceeded",
                    message=(
                        f"Rs {status.spent:,.0f} spent against a Rs {status.limit:,.0f} "
                        f"budget, with {status.days_remaining} days left in the month."
                    ),
                    severity=Severity.URGENT,
                    kind="budget",
                    category=status.category,
                    amount=status.spent - status.limit,
                )
            )
        elif status.percent_used >= alert_at_percent:
            alerts.append(
                Alert(
                    title=f"{status.category} budget {status.percent_used:.0f}% used",
                    message=(
                        f"Rs {status.remaining:,.0f} left with {status.days_remaining} "
                        f"days to go - about Rs {status.daily_allowance:,.0f} a day."
                    ),
                    severity=Severity.WARNING,
                    kind="budget",
                    category=status.category,
                    amount=status.remaining,
                )
            )
        elif status.projected_over and status.days_remaining > 3:
            # Not over yet, but the current pace gets there - which is the only
            # point at which the warning is still useful.
            alerts.append(
                Alert(
                    title=f"{status.category} is on track to go over",
                    message=(
                        f"At the current pace you will spend about "
                        f"Rs {status.projected:,.0f} against a Rs {status.limit:,.0f} "
                        f"budget. Rs {status.daily_allowance:,.0f} a day keeps you inside it."
                    ),
                    severity=Severity.WARNING,
                    kind="budget",
                    category=status.category,
                    amount=status.projected - status.limit,
                )
            )
    return alerts


def forecast_alerts(
    forecast: SpendForecast,
    budgets: dict[str, float],
) -> list[Alert]:
    """Alerts where next month's forecast already exceeds a budget."""
    budgets = load_budgets(budgets)
    if not budgets or not forecast.categories:
        return []

    alerts: list[Alert] = []
    for category_forecast in forecast.categories:
        limit = budgets.get(category_forecast.category)
        if limit is None or category_forecast.predicted <= limit:
            continue
        overrun = category_forecast.predicted - limit
        alerts.append(
            Alert(
                title=f"{category_forecast.category} forecast to exceed its budget",
                message=(
                    f"Next month looks like Rs {category_forecast.predicted:,.0f} "
                    f"against a Rs {limit:,.0f} budget, about Rs {overrun:,.0f} over. "
                    f"Either raise the budget or plan to cut back."
                ),
                severity=Severity.INFO,
                kind="forecast",
                category=category_forecast.category,
                amount=overrun,
            )
        )
    return alerts


def recurring_alerts(
    recurring: list[RecurringPayment],
    *,
    within_days: int | None = None,
    today: pd.Timestamp | None = None,
) -> list[Alert]:
    """Alerts for recurring payments due soon, and for ones that did not arrive."""
    from fincat.analytics.recurring import missed_payments, upcoming_payments

    if within_days is None:
        within_days = int(load_settings().get("budgets.upcoming_bill_days", 7))

    alerts: list[Alert] = []

    for payment in upcoming_payments(recurring, within_days=within_days, today=today):
        days = payment.days_until_next(today=today)
        when = "today" if days == 0 else f"in {days} day{'s' if days != 1 else ''}"
        alerts.append(
            Alert(
                title=f"{payment.merchant} renews {when}",
                message=(
                    f"Rs {payment.latest_amount:,.0f}, {payment.frequency}, "
                    f"due {payment.next_expected:%d %b}. "
                    f"That is Rs {payment.yearly_cost:,.0f} a year."
                ),
                severity=Severity.INFO,
                kind="recurring",
                category=payment.category,
                amount=payment.latest_amount,
            )
        )

    for payment in missed_payments(recurring, today=today):
        overdue = -payment.days_until_next(today=today)
        alerts.append(
            Alert(
                title=f"{payment.merchant} payment has not arrived",
                message=(
                    f"Rs {payment.latest_amount:,.0f} was expected on "
                    f"{payment.next_expected:%d %b}, {overdue} days ago. "
                    "It may have failed, or you may have cancelled it."
                ),
                severity=Severity.WARNING,
                kind="recurring",
                category=payment.category,
                amount=payment.latest_amount,
            )
        )

    return alerts


def anomaly_alerts(anomalies: list[Anomaly], *, limit: int = 3) -> list[Alert]:
    """Alerts for the most unusual transactions."""
    return [
        Alert(
            title="Unusual transaction",
            message=anomaly.reason,
            severity=Severity.WARNING,
            kind="anomaly",
            category=anomaly.category,
            amount=anomaly.amount,
        )
        for anomaly in anomalies[:limit]
    ]


def savings_suggestions(recurring: list[RecurringPayment]) -> list[Alert]:
    """Suggest reviewing subscriptions, with the yearly figure attached.

    The yearly number is the point: 649 rupees a month does not feel like a
    decision, 7,788 rupees a year does.
    """
    subscriptions = [
        payment
        for payment in recurring
        if payment.category == "Subscriptions & entertainment"
    ]
    if not subscriptions:
        return []

    yearly = sum(payment.yearly_cost for payment in subscriptions)
    names = ", ".join(payment.merchant for payment in subscriptions[:4])
    if len(subscriptions) > 4:
        names += f" and {len(subscriptions) - 4} more"

    return [
        Alert(
            title=f"{len(subscriptions)} subscriptions cost Rs {yearly:,.0f} a year",
            message=(
                f"{names}. Cancelling the ones you no longer use is the easiest "
                "saving available."
            ),
            severity=Severity.INFO,
            kind="recurring",
            amount=yearly,
        )
    ]


@dataclass
class AlertBundle:
    """Every alert for the dashboard, ranked."""

    alerts: list[Alert] = field(default_factory=list)

    @property
    def urgent(self) -> list[Alert]:
        return [a for a in self.alerts if a.severity is Severity.URGENT]

    def by_kind(self, kind: str) -> list[Alert]:
        return [a for a in self.alerts if a.kind == kind]

    def top(self, n: int = 5) -> list[Alert]:
        return self.alerts[:n]

    def __len__(self) -> int:
        return len(self.alerts)


def build_alerts(
    df: pd.DataFrame,
    *,
    budgets: dict[str, float] | None = None,
    recurring: list[RecurringPayment] | None = None,
    anomalies: list[Anomaly] | None = None,
    forecast: SpendForecast | None = None,
    today: pd.Timestamp | None = None,
) -> AlertBundle:
    """Collect every alert and rank them.

    Ordering is by severity, then by rupee impact: a dashboard showing eight
    alerts has effectively shown none, so the ones that matter must be first.
    """
    budgets = load_budgets(budgets)
    alerts: list[Alert] = []

    if budgets:
        statuses = budget_status(df, budgets, today=today)
        alerts.extend(budget_alerts(statuses))
        if forecast is not None and bool(
            load_settings().get("budgets.forecast_overrun_alert", True)
        ):
            alerts.extend(forecast_alerts(forecast, budgets))

    if recurring:
        alerts.extend(recurring_alerts(recurring, today=today))
        alerts.extend(savings_suggestions(recurring))

    if anomalies:
        alerts.extend(anomaly_alerts(anomalies))

    alerts.sort(key=lambda a: (int(a.severity), a.amount), reverse=True)
    return AlertBundle(alerts=alerts)


__all__ = [
    "Alert",
    "AlertBundle",
    "BudgetStatus",
    "Severity",
    "anomaly_alerts",
    "budget_alerts",
    "budget_status",
    "build_alerts",
    "forecast_alerts",
    "load_budgets",
    "recurring_alerts",
    "savings_suggestions",
]
