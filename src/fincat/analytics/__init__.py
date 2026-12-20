"""Analytics: recurring payments, anomalies, forecasting and budgets."""

from __future__ import annotations

from fincat.analytics.recurring import (
    RecurringPayment,
    detect_recurring,
    upcoming_payments,
)

__all__ = [
    "RecurringPayment",
    "detect_recurring",
    "upcoming_payments",
]
