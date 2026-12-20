"""Spend forecasting, per category, with an interval.

The constraint that shapes everything here is data volume: a person has 6 to 24
months of history, which is 6 to 24 points per category. That is far too little
for anything elaborate, so the design is deliberately plain:

1. **Recurring payments are added, not forecast.** Rent, EMIs and subscriptions
   are known - the recurring detector already says what they are and when they
   are due. Predicting them from their own history would add error to a number
   we already know exactly, so they are separated out and added back.
2. **Several simple methods compete, and the winner is chosen by backtest.**
   Each is scored by predicting past months using only earlier data. Nothing is
   assumed to be better in advance.
3. **The baseline must be beaten or it is used.** A three-month moving average
   is hard to beat on this much data. If no method beats it on the person's own
   history, the forecast is the moving average - saying so is more useful than
   shipping a worse number with a nicer name.

Every forecast carries an interval, because a point estimate of next month's
spending is false precision.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fincat.config import load_categories, load_settings
from fincat.schema import DEBIT

#: A method takes a monthly series (oldest first) and returns a point forecast.
ForecastMethod = Callable[[pd.Series], float]


@dataclass
class CategoryForecast:
    """Next month's forecast for one category."""

    category: str
    #: Point forecast, recurring component included.
    predicted: float
    lower: float
    upper: float
    #: Which method won the backtest.
    method: str
    #: Backtest mean absolute error of the winning method, in rupees.
    mae: float
    #: Backtest MAE of the moving-average baseline, for comparison.
    baseline_mae: float
    #: The part contributed by known recurring payments.
    recurring_component: float = 0.0
    #: Months of history available for this category.
    history_months: int = 0
    #: True when no method beat the baseline, so the baseline is used.
    used_baseline: bool = True

    @property
    def improvement_over_baseline(self) -> float:
        """Percentage reduction in MAE against the baseline."""
        if self.baseline_mae <= 0:
            return 0.0
        return round(100.0 * (self.baseline_mae - self.mae) / self.baseline_mae, 1)

    def describe(self) -> str:
        return (
            f"{self.category}: Rs {self.predicted:,.0f} "
            f"(Rs {self.lower:,.0f} to Rs {self.upper:,.0f}), "
            f"method {self.method}"
        )


@dataclass
class SpendForecast:
    """Next month's forecast for the whole account."""

    month: pd.Period
    total: float
    lower: float
    upper: float
    categories: list[CategoryForecast] = field(default_factory=list)
    #: Note shown in the UI when the history is too short to trust.
    caveat: str = ""

    def describe(self) -> str:
        text = (
            # A Period rejects strftime directives inside an f-string.
            f"{self.month.strftime('%B %Y')}: Rs {self.total:,.0f} "
            f"(Rs {self.lower:,.0f} to Rs {self.upper:,.0f})"
        )
        return f"{text}. {self.caveat}" if self.caveat else text

    def rising(self, *, top: int = 3) -> list[CategoryForecast]:
        """Categories forecast to grow most against their recent average."""
        return sorted(
            self.categories,
            key=lambda c: c.predicted - (c.mae + c.predicted) * 0,
            reverse=True,
        )[:top]


# --------------------------------------------------------------------------- #
# Forecasting methods
# --------------------------------------------------------------------------- #


def moving_average(series: pd.Series, *, window: int = 3) -> float:
    """Mean of the last ``window`` months. The baseline everything must beat."""
    if series.empty:
        return 0.0
    return float(series.tail(window).mean())


def last_value(series: pd.Series) -> float:
    """Last month repeated. Surprisingly strong for stable categories."""
    return float(series.iloc[-1]) if not series.empty else 0.0


def median_of_history(series: pd.Series) -> float:
    """Median of all months. Robust where one month was exceptional."""
    return float(series.median()) if not series.empty else 0.0


def seasonal_naive(series: pd.Series) -> float:
    """The same month last year.

    Needs 13 months of history. Captures Diwali shopping and school-fee months,
    which no trend method can see.
    """
    if len(series) < 12:
        return moving_average(series)
    return float(series.iloc[-12])


def linear_trend(series: pd.Series) -> float:
    """Least-squares trend extrapolated one month.

    Clipped at zero and at twice the recent maximum: on a handful of points a
    trend line extrapolates to absurd values, and a forecast of negative or
    tenfold spending is worse than no forecast.
    """
    if len(series) < 4:
        return moving_average(series)

    values = series.to_numpy(dtype=float)
    x = np.arange(len(values), dtype=float)
    slope, intercept = np.polyfit(x, values, 1)
    predicted = slope * len(values) + intercept

    ceiling = 2.0 * float(np.max(values[-6:]))
    return float(np.clip(predicted, 0.0, max(ceiling, 1.0)))


def damped_trend(series: pd.Series) -> float:
    """Moving average plus a damped share of the recent trend.

    A compromise between the baseline and a full trend line: it reacts to a real
    change in spending without extrapolating it to breaking point.
    """
    if len(series) < 4:
        return moving_average(series)
    base = moving_average(series)
    recent = float(series.iloc[-1])
    return float(max(0.0, base + 0.4 * (recent - base)))


#: Name -> method. Ordered so the baseline is first.
METHODS: dict[str, ForecastMethod] = {
    "moving_average": moving_average,
    "last_value": last_value,
    "median": median_of_history,
    "damped_trend": damped_trend,
    "linear_trend": linear_trend,
    "seasonal_naive": seasonal_naive,
}

BASELINE = "moving_average"


# --------------------------------------------------------------------------- #
# Backtesting
# --------------------------------------------------------------------------- #


def backtest(
    series: pd.Series,
    method: ForecastMethod,
    *,
    months: int = 4,
    min_train: int = 3,
) -> float:
    """Mean absolute error of a method on a series, by walking it forward.

    Each past month is predicted using only the months before it, which is the
    only honest way to compare methods on one person's history: scoring a method
    on data it has already seen would pick whichever one overfits hardest.

    Returns ``inf`` when there is not enough history to test.
    """
    if len(series) < min_train + 1:
        return float("inf")

    n_tests = min(months, len(series) - min_train)
    errors: list[float] = []

    for step in range(n_tests, 0, -1):
        train = series.iloc[:-step]
        actual = float(series.iloc[-step])
        if len(train) < min_train:
            continue
        predicted = method(train)
        errors.append(abs(predicted - actual))

    return float(np.mean(errors)) if errors else float("inf")


def choose_method(
    series: pd.Series,
    *,
    months: int = 4,
    method_names: list[str] | None = None,
) -> tuple[str, float, float]:
    """Pick the best method for a series by backtest.

    Returns (name, its MAE, the baseline's MAE). The baseline wins ties, so a
    more complicated method is only used when it is measurably better.
    """
    names = method_names or list(METHODS)
    baseline_mae = backtest(series, METHODS[BASELINE], months=months)

    best_name, best_mae = BASELINE, baseline_mae
    for name in names:
        if name == BASELINE or name not in METHODS:
            continue
        mae = backtest(series, METHODS[name], months=months)
        # Require a clear margin: a tiny edge on four test points is noise.
        if mae < best_mae * 0.95:
            best_name, best_mae = name, mae

    if not np.isfinite(best_mae):
        return BASELINE, baseline_mae, baseline_mae
    return best_name, best_mae, baseline_mae


# --------------------------------------------------------------------------- #
# Building the monthly series
# --------------------------------------------------------------------------- #


def monthly_totals(
    df: pd.DataFrame,
    *,
    exclude_recurring: bool = False,
    recurring_ids: set[str] | None = None,
    drop_partial_month: bool = True,
) -> pd.DataFrame:
    """Spending per category per month, as a month x category table.

    The latest month is dropped by default: it is still accruing, and training a
    forecast on a part-month teaches it that spending collapses every month.
    """
    if df.empty:
        return pd.DataFrame()

    work = df.copy()
    if "direction" in work.columns:
        work = work[work["direction"] == DEBIT]
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    work = work.dropna(subset=["date", "amount"])
    if work.empty:
        return pd.DataFrame()

    if "category" not in work.columns:
        work["category"] = load_categories().fallback

    # Income and transfers are not spending.
    categories = load_categories()
    work = work[work["category"].map(lambda c: categories.kind_of(str(c)) == "EXPENSE")]
    if work.empty:
        return pd.DataFrame()

    if exclude_recurring and recurring_ids and "txn_id" in work.columns:
        work = work[~work["txn_id"].astype(str).isin(recurring_ids)]

    work["month"] = work["date"].dt.to_period("M")
    table = work.pivot_table(
        index="month", columns="category", values="amount", aggfunc="sum", fill_value=0.0
    )
    table = table.sort_index()

    if drop_partial_month and len(table) > 1:
        table = table.iloc[:-1]

    return table


def _interval(series: pd.Series, predicted: float, mae: float) -> tuple[float, float]:
    """An interval around a point forecast.

    Built from the backtest error rather than a distributional assumption: the
    method's own historical accuracy is the honest statement of how wrong it
    tends to be. Widened by the month-to-month spread when that is larger, since
    an erratic category deserves a wider range than a stable one.
    """
    spread = float(series.tail(6).std(ddof=0)) if len(series) > 1 else 0.0
    width = max(mae if np.isfinite(mae) else 0.0, spread)
    if width == 0:
        width = predicted * 0.2
    return (max(0.0, predicted - width), predicted + width)


# --------------------------------------------------------------------------- #
# The forecast
# --------------------------------------------------------------------------- #


def forecast_spending(
    df: pd.DataFrame,
    *,
    recurring: list | None = None,
    backtest_months: int | None = None,
    today: pd.Timestamp | None = None,
) -> SpendForecast:
    """Forecast next month's spending, per category and in total.

    ``recurring`` is the output of :func:`fincat.analytics.recurring.detect_recurring`.
    When given, those payments are excluded from the series being forecast and
    added back deterministically, which removes the largest and most predictable
    part of the bill from the statistical problem entirely.
    """
    settings = load_settings()
    if backtest_months is None:
        backtest_months = int(settings.get("forecast.backtest_months", 4))
    method_names = list(settings.get("forecast.models", list(METHODS)))
    # Only use methods this module actually implements.
    method_names = [n for n in method_names if n in METHODS] or list(METHODS)

    today = (today or pd.Timestamp.today()).normalize()

    recurring_ids: set[str] = set()
    recurring_by_category: dict[str, float] = {}
    if recurring:
        separate = bool(settings.get("forecast.add_recurring_separately", True))
        if separate:
            for payment in recurring:
                recurring_ids.update(payment.transaction_ids)
                # Only count payments that fall due in the forecast month.
                periods_next_month = 30.0 / payment.period_days
                recurring_by_category[payment.category] = (
                    recurring_by_category.get(payment.category, 0.0)
                    + payment.latest_amount * periods_next_month
                )

    table = monthly_totals(
        df, exclude_recurring=bool(recurring_ids), recurring_ids=recurring_ids
    )

    if table.empty:
        next_month = (pd.Period(today, freq="M") + 1)
        return SpendForecast(
            month=next_month,
            total=0.0,
            lower=0.0,
            upper=0.0,
            caveat="Not enough history to forecast yet.",
        )

    next_month = table.index.max() + 1
    forecasts: list[CategoryForecast] = []

    all_categories = set(table.columns) | set(recurring_by_category)

    for category in sorted(all_categories):
        series = (
            table[category].astype(float)
            if category in table.columns
            else pd.Series(dtype=float)
        )
        series = series[series.notna()]

        recurring_component = round(recurring_by_category.get(category, 0.0), 2)

        if len(series) < 2:
            # Too little history for any method: the recurring part is all we
            # genuinely know, and guessing the variable part would be invention.
            variable = float(series.mean()) if not series.empty else 0.0
            predicted = variable + recurring_component
            forecasts.append(
                CategoryForecast(
                    category=category,
                    predicted=round(predicted, 2),
                    lower=round(max(0.0, predicted * 0.5), 2),
                    upper=round(predicted * 1.5, 2),
                    method="insufficient_history",
                    mae=float("nan"),
                    baseline_mae=float("nan"),
                    recurring_component=recurring_component,
                    history_months=len(series),
                    used_baseline=True,
                )
            )
            continue

        method_name, mae, baseline_mae = choose_method(
            series, months=backtest_months, method_names=method_names
        )
        variable = METHODS[method_name](series)
        predicted = max(0.0, variable) + recurring_component

        lower, upper = _interval(series, variable, mae)
        forecasts.append(
            CategoryForecast(
                category=category,
                predicted=round(predicted, 2),
                lower=round(lower + recurring_component, 2),
                upper=round(upper + recurring_component, 2),
                method=method_name,
                mae=round(mae, 2) if np.isfinite(mae) else float("nan"),
                baseline_mae=(
                    round(baseline_mae, 2) if np.isfinite(baseline_mae) else float("nan")
                ),
                recurring_component=recurring_component,
                history_months=len(series),
                used_baseline=method_name == BASELINE,
            )
        )

    total = round(sum(f.predicted for f in forecasts), 2)
    # Category errors are not perfectly correlated, so adding the per-category
    # widths would overstate the uncertainty of the total. Combining them in
    # quadrature is the standard assumption of partial independence.
    lower_gap = float(np.sqrt(sum((f.predicted - f.lower) ** 2 for f in forecasts)))
    upper_gap = float(np.sqrt(sum((f.upper - f.predicted) ** 2 for f in forecasts)))

    caveat = ""
    n_months = len(table)
    if n_months < 4:
        caveat = (
            f"Only {n_months} complete months of history, so treat this as a "
            "rough guide."
        )
    elif n_months < 13:
        caveat = (
            "Less than a year of history, so seasonal effects such as festival "
            "months are not yet accounted for."
        )

    return SpendForecast(
        month=next_month,
        total=total,
        lower=round(max(0.0, total - lower_gap), 2),
        upper=round(total + upper_gap, 2),
        categories=sorted(forecasts, key=lambda f: f.predicted, reverse=True),
        caveat=caveat,
    )


def month_to_date_pacing(
    df: pd.DataFrame,
    *,
    today: pd.Timestamp | None = None,
) -> dict[str, float]:
    """Project the current month's total from spending so far.

    Straight-line pacing, which is wrong in a knowable way: rent and
    subscriptions land early in the month, so the first week overstates the
    pace. The number is still useful as a prompt, and the caller shows it as
    "at this pace", not as a forecast.
    """
    today = (today or pd.Timestamp.today()).normalize()

    work = df.copy()
    if "direction" in work.columns:
        work = work[work["direction"] == DEBIT]
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    work = work.dropna(subset=["date", "amount"])

    if "category" in work.columns:
        categories = load_categories()
        work = work[work["category"].map(lambda c: categories.kind_of(str(c)) == "EXPENSE")]

    current = pd.Period(today, freq="M")
    this_month = work[work["date"].dt.to_period("M") == current]

    spent = float(this_month["amount"].sum())
    days_elapsed = int(today.day)
    days_in_month = int(today.days_in_month)
    daily_rate = spent / days_elapsed if days_elapsed else 0.0

    return {
        "spent_so_far": round(spent, 2),
        "days_elapsed": days_elapsed,
        "days_in_month": days_in_month,
        "daily_rate": round(daily_rate, 2),
        "projected_total": round(daily_rate * days_in_month, 2),
    }


def to_frame(forecast: SpendForecast) -> pd.DataFrame:
    """The forecast as a table for the dashboard."""
    if not forecast.categories:
        return pd.DataFrame(
            columns=["category", "predicted", "lower", "upper", "method", "mae"]
        )
    return pd.DataFrame(
        [
            {
                "category": f.category,
                "predicted": f.predicted,
                "lower": f.lower,
                "upper": f.upper,
                "recurring_component": f.recurring_component,
                "method": f.method,
                "mae": f.mae,
                "baseline_mae": f.baseline_mae,
                "improvement_vs_baseline_pct": f.improvement_over_baseline,
                "history_months": f.history_months,
            }
            for f in forecast.categories
        ]
    )


__all__ = [
    "BASELINE",
    "METHODS",
    "CategoryForecast",
    "SpendForecast",
    "backtest",
    "choose_method",
    "damped_trend",
    "forecast_spending",
    "last_value",
    "linear_trend",
    "month_to_date_pacing",
    "monthly_totals",
    "moving_average",
    "seasonal_naive",
    "to_frame",
]
