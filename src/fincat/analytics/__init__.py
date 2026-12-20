"""Analytics: recurring payments, anomalies, forecasting and budgets."""

from __future__ import annotations

from fincat.analytics.anomalies import (
    Anomaly,
    MonthlyAnomaly,
    detect_all,
    detect_amount_anomalies,
    detect_monthly_anomalies,
    detect_new_merchant_anomalies,
)
from fincat.analytics.budgets import (
    Alert,
    AlertBundle,
    BudgetStatus,
    Severity,
    budget_status,
    build_alerts,
)
from fincat.analytics.forecast import (
    CategoryForecast,
    SpendForecast,
    forecast_spending,
    month_to_date_pacing,
    monthly_totals,
)
from fincat.analytics.recurring import (
    RecurringPayment,
    detect_recurring,
    missed_payments,
    upcoming_payments,
)

__all__ = [
    "Alert",
    "AlertBundle",
    "Anomaly",
    "BudgetStatus",
    "CategoryForecast",
    "MonthlyAnomaly",
    "RecurringPayment",
    "Severity",
    "SpendForecast",
    "budget_status",
    "build_alerts",
    "detect_all",
    "detect_amount_anomalies",
    "detect_monthly_anomalies",
    "detect_new_merchant_anomalies",
    "detect_recurring",
    "forecast_spending",
    "missed_payments",
    "month_to_date_pacing",
    "monthly_totals",
    "upcoming_payments",
]
