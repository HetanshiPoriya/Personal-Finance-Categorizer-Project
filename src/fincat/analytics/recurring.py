"""Recurring payment detection: subscriptions, rent, EMIs and SIPs.

The algorithm groups debits by counterparty and asks whether the dates form a
regular series and the amounts are stable.

Two details decide whether this works on real statements:

* **Monthly means "the same day each month", not "every 30 days".** A payment on
  the 31st of January is 28 days before the 28th of February, and rent on the
  3rd drifts whenever the 3rd is a Sunday. Measuring the gap in days therefore
  rejects genuinely monthly payments. The detector checks calendar regularity -
  the day of the month - alongside the day gap.
* **Amounts vary by kind.** A subscription is identical every month; an
  electricity bill is not. One tolerance for both either misses every bill or
  accepts every pair of coincidentally similar payments, so the tolerance is
  per-category and configurable.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd

from fincat.config import load_categories, load_settings
from fincat.schema import DEBIT


@dataclass
class RecurringPayment:
    """A detected recurring payment."""

    #: Grouping key: UPI handle where available, else the merchant name.
    counterparty: str
    merchant: str
    category: str
    #: 7, 14, 30, 90 or 365 - the nominal period, not the measured mean.
    period_days: int
    #: Human label for the period.
    frequency: str
    typical_amount: float
    #: Most recent amount, which differs from typical after a price rise.
    latest_amount: float
    occurrences: int
    first_seen: pd.Timestamp
    last_seen: pd.Timestamp
    next_expected: pd.Timestamp
    #: Day of the month the payment usually lands on (None for weekly).
    day_of_month: int | None = None
    #: Coefficient of variation of the amounts; 0 means perfectly stable.
    amount_variation: float = 0.0
    #: 0-1, how regular the series is.
    confidence: float = 0.0
    #: True when the amount changed materially during the history.
    amount_changed: bool = False
    transaction_ids: list[str] = field(default_factory=list)

    @property
    def yearly_cost(self) -> float:
        """What this payment costs over a year at the current amount."""
        periods_per_year = 365.25 / self.period_days
        return round(self.latest_amount * periods_per_year, 2)

    @property
    def is_overdue(self) -> bool:
        """Whether the next payment was expected before today."""
        return self.next_expected.normalize() < pd.Timestamp.today().normalize()

    def days_until_next(self, *, today: pd.Timestamp | None = None) -> int:
        today = (today or pd.Timestamp.today()).normalize()
        return int((self.next_expected.normalize() - today).days)

    def describe(self) -> str:
        label = self.merchant if self.merchant != "PERSON" else self.counterparty
        text = (
            f"{label}: {self.frequency}, Rs {self.latest_amount:,.0f}, "
            f"next on {self.next_expected:%d %b %Y}"
        )
        if self.amount_changed:
            text += f" (was Rs {self.typical_amount:,.0f})"
        return text


#: Nominal period -> label.
FREQUENCY_LABELS: dict[int, str] = {
    7: "weekly",
    14: "fortnightly",
    15: "twice a month",
    30: "monthly",
    31: "monthly",
    90: "quarterly",
    365: "yearly",
}


def _coefficient_of_variation(values: list[float]) -> float:
    """Standard deviation over the mean; 0 for a constant series."""
    if len(values) < 2:
        return 0.0
    mean = statistics.fmean(values)
    if mean == 0:
        return 0.0
    return statistics.pstdev(values) / abs(mean)


def _month_index(timestamp: pd.Timestamp) -> int:
    """Months since year zero, so month arithmetic ignores day length."""
    return timestamp.year * 12 + timestamp.month


def _calendar_monthly_score(dates: list[pd.Timestamp]) -> tuple[bool, int | None]:
    """Whether dates land on the same day each month, and which day.

    This is what makes monthly detection work. Day gaps between monthly payments
    range from 28 to 31, and a payment on the 31st can land on the 28th of a
    short month, so a 30-day test with a few days' tolerance either misses real
    subscriptions or accepts irregular ones. Checking the calendar day directly
    is both stricter and more forgiving in the right places.
    """
    if len(dates) < 2:
        return False, None

    months = [_month_index(d) for d in dates]
    gaps = [b - a for a, b in zip(months, months[1:], strict=False)]
    if not gaps or any(gap != 1 for gap in gaps):
        return False, None

    days = [d.day for d in dates]
    # A payment due on the 31st lands on the 28th-30th in shorter months, and a
    # weekend pushes a debit by a day or two, so allow a few days of spread.
    spread = max(days) - min(days)
    if spread <= 3 or min(days) >= 28:
        return True, int(statistics.median(days))
    return False, None


def _match_period(mean_gap: float, allowed: list[int], tolerance: int) -> int | None:
    """Snap a measured mean gap to the nearest allowed nominal period."""
    best: int | None = None
    best_distance = float("inf")
    for period in allowed:
        distance = abs(mean_gap - period)
        if distance <= tolerance and distance < best_distance:
            best, best_distance = period, distance
    return best


def _next_monthly_date(last: pd.Timestamp, day_of_month: int) -> pd.Timestamp:
    """The same calendar day in the following month, clamped to month length."""
    year = last.year + (last.month == 12)
    month = (last.month % 12) + 1
    days_in_month = pd.Timestamp(year=year, month=month, day=1).days_in_month
    return pd.Timestamp(year=year, month=month, day=min(day_of_month, days_in_month))


def detect_recurring(
    df: pd.DataFrame,
    *,
    min_occurrences: int | None = None,
    today: pd.Timestamp | None = None,
) -> list[RecurringPayment]:
    """Find recurring payments in a categorized transactions frame.

    Only debits are considered: a salary credit is regular too, but it is income
    and belongs in the forecast's income side rather than the subscription list.
    """
    settings = load_settings()
    categories = load_categories()

    if min_occurrences is None:
        min_occurrences = int(settings.get("recurring.min_occurrences", 3))
    allowed = list(settings.get("recurring.allowed_period_days", [7, 14, 30, 90, 365]))
    tolerance = int(settings.get("recurring.period_tolerance_days", 4))
    cv_max = float(settings.get("recurring.amount_cv_max", 0.12))
    cv_max_variable = float(settings.get("recurring.amount_cv_max_variable", 0.40))
    variable_categories = set(settings.get("recurring.variable_categories", []))

    if df.empty:
        return []

    work = df.copy()
    if "direction" in work.columns:
        work = work[work["direction"] == DEBIT]
    if work.empty:
        return []

    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.dropna(subset=["date"])
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    work = work.dropna(subset=["amount"])

    if "counterparty_ref" not in work.columns:
        from fincat.features.narration import add_features

        work = add_features(work)

    # Peer transfers are excluded: paying a friend every month is not a
    # subscription, and grouping them would fill the list with people.
    if "is_person" in work.columns:
        work = work[~work["is_person"].fillna(False).astype(bool)]
    if work.empty:
        return []

    results: list[RecurringPayment] = []

    for counterparty, group in work.groupby("counterparty_ref", dropna=True):
        if not counterparty or len(group) < min_occurrences:
            continue

        group = group.sort_values("date")
        dates = [pd.Timestamp(d) for d in group["date"]]
        amounts = [float(a) for a in group["amount"]]

        category = (
            str(group["category"].mode().iloc[0])
            if "category" in group.columns and not group["category"].isna().all()
            else categories.fallback
        )
        merchant = (
            str(group["merchant"].mode().iloc[0])
            if "merchant" in group.columns and not group["merchant"].isna().all()
            else str(counterparty)
        )

        # --- is the amount stable enough for this kind of payment? --------
        variation = _coefficient_of_variation(amounts)
        limit = cv_max_variable if category in variable_categories else cv_max

        # A price rise splits the series into two stable halves; judge the
        # recent half, so a subscription that went up is still recurring.
        recent = amounts[-min_occurrences:]
        recent_variation = _coefficient_of_variation(recent)
        amount_changed = variation > limit and recent_variation <= limit
        if min(variation, recent_variation) > limit:
            continue

        # --- is the timing regular? ---------------------------------------
        gaps = [(b - a).days for a, b in zip(dates, dates[1:], strict=False)]
        if not gaps or any(gap <= 0 for gap in gaps):
            continue
        mean_gap = float(np.mean(gaps))

        is_monthly, day_of_month = _calendar_monthly_score(dates)
        if is_monthly:
            period = 30
        else:
            matched = _match_period(mean_gap, allowed, tolerance)
            if matched is None:
                continue
            period = matched
            # Reject a series whose individual gaps wander even though the mean
            # happens to land on a period.
            if max(abs(gap - period) for gap in gaps) > tolerance * 2:
                continue

        frequency = FREQUENCY_LABELS.get(period, f"every {period} days")

        # --- when is the next one due? ------------------------------------
        last_date = dates[-1]
        if period == 30 and day_of_month is not None:
            next_expected = _next_monthly_date(last_date, day_of_month)
        else:
            next_expected = last_date + timedelta(days=period)

        # --- how confident are we? ----------------------------------------
        gap_regularity = 1.0 - min(
            1.0, (statistics.pstdev(gaps) / period if len(gaps) > 1 else 0.0)
        )
        amount_stability = 1.0 - min(1.0, min(variation, recent_variation) / max(limit, 1e-9))
        evidence = min(1.0, len(dates) / 6.0)
        confidence = round(
            0.45 * gap_regularity + 0.3 * amount_stability + 0.25 * evidence, 3
        )

        results.append(
            RecurringPayment(
                counterparty=str(counterparty),
                merchant=merchant,
                category=category,
                period_days=period,
                frequency=frequency,
                typical_amount=round(float(statistics.median(amounts)), 2),
                latest_amount=round(amounts[-1], 2),
                occurrences=len(dates),
                first_seen=dates[0],
                last_seen=last_date,
                next_expected=next_expected,
                day_of_month=day_of_month,
                amount_variation=round(variation, 4),
                confidence=confidence,
                amount_changed=amount_changed,
                transaction_ids=(
                    group["txn_id"].astype(str).tolist() if "txn_id" in group.columns else []
                ),
            )
        )

    results.sort(key=lambda r: r.yearly_cost, reverse=True)
    return results


def upcoming_payments(
    recurring: list[RecurringPayment],
    *,
    within_days: int | None = None,
    today: pd.Timestamp | None = None,
) -> list[RecurringPayment]:
    """Recurring payments due soon, nearest first."""
    if within_days is None:
        within_days = int(load_settings().get("budgets.upcoming_bill_days", 7))
    today = (today or pd.Timestamp.today()).normalize()

    due = [
        payment
        for payment in recurring
        if 0 <= payment.days_until_next(today=today) <= within_days
    ]
    return sorted(due, key=lambda r: r.next_expected)


def missed_payments(
    recurring: list[RecurringPayment],
    *,
    grace_days: int = 5,
    today: pd.Timestamp | None = None,
) -> list[RecurringPayment]:
    """Recurring payments that should have arrived and have not.

    Useful as an alert ("your rent has not gone out"), but it needs a grace
    period: a weekend or a bank holiday delays a debit by a day or two without
    anything being wrong.
    """
    today = (today or pd.Timestamp.today()).normalize()
    return [
        payment
        for payment in recurring
        if payment.days_until_next(today=today) < -grace_days
    ]


def to_frame(recurring: list[RecurringPayment]) -> pd.DataFrame:
    """Recurring payments as a table for the dashboard."""
    if not recurring:
        return pd.DataFrame(
            columns=[
                "merchant",
                "category",
                "frequency",
                "typical_amount",
                "latest_amount",
                "yearly_cost",
                "occurrences",
                "next_expected",
                "confidence",
            ]
        )
    return pd.DataFrame(
        [
            {
                "merchant": r.merchant,
                "counterparty": r.counterparty,
                "category": r.category,
                "frequency": r.frequency,
                "typical_amount": r.typical_amount,
                "latest_amount": r.latest_amount,
                "yearly_cost": r.yearly_cost,
                "occurrences": r.occurrences,
                "first_seen": r.first_seen,
                "last_seen": r.last_seen,
                "next_expected": r.next_expected,
                "amount_changed": r.amount_changed,
                "confidence": r.confidence,
            }
            for r in recurring
        ]
    )


def total_yearly_subscriptions(recurring: list[RecurringPayment]) -> float:
    """Yearly cost of everything classed as a subscription.

    This is the number behind "cancel what you do not use to save Rs X a year".
    """
    return round(
        sum(
            r.yearly_cost
            for r in recurring
            if r.category == "Subscriptions & entertainment"
        ),
        2,
    )


__all__ = [
    "FREQUENCY_LABELS",
    "RecurringPayment",
    "detect_recurring",
    "missed_payments",
    "to_frame",
    "total_yearly_subscriptions",
    "upcoming_payments",
]
