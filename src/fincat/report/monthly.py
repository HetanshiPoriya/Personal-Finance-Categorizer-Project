"""Monthly PDF report.

A report is not a dashboard on paper. It has to stand on its own: whoever opens
it has no filters to adjust and no tooltips to hover, so every figure carries
the comparison that makes it mean something, and every flag carries the reason
it was raised.

The report is deliberately built from the same analytics objects the dashboard
uses rather than from its own queries. Two code paths that compute "last
month's spending" differently is a bug waiting to be found by whoever notices
the numbers disagree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from fincat.config import load_categories
from fincat.schema import CREDIT, DEBIT

if TYPE_CHECKING:  # pragma: no cover - typing only
    from fincat.analytics.anomalies import Anomaly
    from fincat.analytics.budgets import BudgetStatus
    from fincat.analytics.forecast import SpendForecast
    from fincat.analytics.recurring import RecurringPayment

# --------------------------------------------------------------------------- #
# Look
# --------------------------------------------------------------------------- #

INK = colors.HexColor("#1F2933")
MUTED = colors.HexColor("#7B8794")
ACCENT = colors.HexColor("#4C9A8F")
WARN = colors.HexColor("#C2703D")
RULE = colors.HexColor("#DCE2E8")
BAND = colors.HexColor("#F4F7F8")

PAGE_MARGIN = 18 * mm


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title", parent=base["Title"], fontSize=20, leading=24,
            textColor=INK, alignment=0, spaceAfter=2,
        ),
        "subtitle": ParagraphStyle(
            "subtitle", parent=base["Normal"], fontSize=10, leading=13,
            textColor=MUTED, spaceAfter=10,
        ),
        "h2": ParagraphStyle(
            "h2", parent=base["Heading2"], fontSize=13, leading=16,
            textColor=INK, spaceBefore=14, spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "body", parent=base["Normal"], fontSize=9.5, leading=13.5, textColor=INK
        ),
        "note": ParagraphStyle(
            "note", parent=base["Normal"], fontSize=8.5, leading=12, textColor=MUTED
        ),
        "cell": ParagraphStyle(
            "cell", parent=base["Normal"], fontSize=8.5, leading=11.5, textColor=INK
        ),
        "cell_right": ParagraphStyle(
            "cell_right", parent=base["Normal"], fontSize=8.5, leading=11.5,
            textColor=INK, alignment=TA_RIGHT,
        ),
        "big": ParagraphStyle(
            "big", parent=base["Normal"], fontSize=17, leading=20, textColor=INK
        ),
        "label": ParagraphStyle(
            "label", parent=base["Normal"], fontSize=8, leading=10, textColor=MUTED
        ),
    }


def rupees(value: float | None, *, decimals: int = 0) -> str:
    """Format for print.

    The rupee glyph is avoided: the built-in PDF fonts do not carry it, and a
    report full of black boxes is worse than one that spells out Rs.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "-"
    return f"Rs {value:,.{decimals}f}"


# --------------------------------------------------------------------------- #
# What goes in the report
# --------------------------------------------------------------------------- #


@dataclass
class ReportData:
    """Everything the report needs, already computed."""

    transactions: pd.DataFrame
    month: pd.Period
    recurring: list[RecurringPayment] = field(default_factory=list)
    anomalies: list[Anomaly] = field(default_factory=list)
    budgets: list[BudgetStatus] = field(default_factory=list)
    forecast: SpendForecast | None = None
    account_label: str = ""

    @property
    def month_rows(self) -> pd.DataFrame:
        work = self.transactions
        return work[work["date"].dt.to_period("M") == self.month]


def _metric_cell(label: str, value: str, styles: dict[str, ParagraphStyle]) -> list[Any]:
    return [Paragraph(label, styles["label"]), Paragraph(value, styles["big"])]


def _table(
    rows: list[list[Any]],
    widths: list[float],
    *,
    align_right: tuple[int, ...] = (),
    band: bool = True,
) -> Table:
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    style = [
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("TEXTCOLOR", (0, 0), (-1, 0), MUTED),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    for column in align_right:
        style.append(("ALIGN", (column, 0), (column, -1), "RIGHT"))
    if band and len(rows) > 2:
        style.append(("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BAND]))
    table.setStyle(TableStyle(style))
    return table


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #


def _header(data: ReportData, styles: dict[str, ParagraphStyle]) -> list[Any]:
    subtitle = f"Generated {datetime.now():%d %B %Y}"
    if data.account_label:
        subtitle = f"{data.account_label} - {subtitle}"
    return [
        Paragraph(f"Spending report - {data.month.strftime('%B %Y')}", styles["title"]),
        Paragraph(subtitle, styles["subtitle"]),
        HRFlowable(width="100%", thickness=0.8, color=RULE, spaceAfter=10),
    ]


def _summary(data: ReportData, styles: dict[str, ParagraphStyle], width: float) -> list[Any]:
    rows = data.month_rows
    categories = load_categories()

    expense = rows[
        (rows["direction"] == DEBIT)
        & rows["category"].map(lambda c: categories.kind_of(str(c)) == "EXPENSE")
    ]
    spent = float(expense["amount"].sum())
    income = float(rows.loc[rows["direction"] == CREDIT, "amount"].sum())

    # The previous complete month, for the comparison.
    previous_rows = data.transactions[
        data.transactions["date"].dt.to_period("M") == data.month - 1
    ]
    previous_expense = previous_rows[
        (previous_rows["direction"] == DEBIT)
        & previous_rows["category"].map(lambda c: categories.kind_of(str(c)) == "EXPENSE")
    ]
    previous_spent = float(previous_expense["amount"].sum())

    if previous_spent > 0:
        delta = spent - previous_spent
        word = "more than" if delta >= 0 else "less than"
        change = f"{rupees(abs(delta))} {word} {(data.month - 1).strftime('%B')}"
    else:
        change = "No previous month to compare with"

    metrics = _table(
        [
            [
                _metric_cell("Spent", rupees(spent), styles),
                _metric_cell("Received", rupees(income), styles),
                _metric_cell("Net", rupees(income - spent), styles),
                _metric_cell("Transactions", f"{len(rows):,}", styles),
            ]
        ],
        [width / 4] * 4,
        band=False,
    )
    metrics.setStyle(TableStyle([("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))

    return [
        Paragraph("Summary", styles["h2"]),
        metrics,
        Paragraph(change, styles["note"]),
    ]


def _categories(data: ReportData, styles: dict[str, ParagraphStyle], width: float) -> list[Any]:
    rows = data.month_rows
    categories = load_categories()
    expense = rows[
        (rows["direction"] == DEBIT)
        & rows["category"].map(lambda c: categories.kind_of(str(c)) == "EXPENSE")
    ]
    if expense.empty:
        return []

    totals = expense.groupby("category")["amount"].agg(["sum", "count"])
    totals = totals.sort_values("sum", ascending=False)
    total = float(totals["sum"].sum())

    previous_rows = data.transactions[
        data.transactions["date"].dt.to_period("M") == data.month - 1
    ]
    previous = previous_rows[previous_rows["direction"] == DEBIT].groupby("category")[
        "amount"
    ].sum()

    body: list[list[Any]] = [
        [
            Paragraph("Category", styles["cell"]),
            Paragraph("Spent", styles["cell_right"]),
            Paragraph("Share", styles["cell_right"]),
            Paragraph("vs previous", styles["cell_right"]),
            Paragraph("Count", styles["cell_right"]),
        ]
    ]
    for name, row in totals.iterrows():
        was = previous.get(name)
        if was is None or pd.isna(was):
            comparison = "new"
        else:
            delta = float(row["sum"]) - float(was)
            comparison = f"{'+' if delta >= 0 else '-'}{rupees(abs(delta))}"
        body.append(
            [
                Paragraph(str(name), styles["cell"]),
                Paragraph(rupees(row["sum"]), styles["cell_right"]),
                Paragraph(f"{row['sum'] / total:.0%}", styles["cell_right"]),
                Paragraph(comparison, styles["cell_right"]),
                Paragraph(f"{int(row['count'])}", styles["cell_right"]),
            ]
        )

    widths = [width * 0.34, width * 0.17, width * 0.12, width * 0.22, width * 0.15]
    return [
        Paragraph("Where the money went", styles["h2"]),
        _table(body, widths, align_right=(1, 2, 3, 4)),
    ]


def _merchants(data: ReportData, styles: dict[str, ParagraphStyle], width: float) -> list[Any]:
    rows = data.month_rows
    spend = rows[rows["direction"] == DEBIT].copy()
    if spend.empty:
        return []

    spend["name"] = spend["merchant"].fillna("").replace("", pd.NA)
    spend["name"] = spend["name"].fillna(spend.get("counterparty_ref")).fillna("Unknown")
    top = spend.groupby("name")["amount"].agg(["sum", "count"]).sort_values(
        "sum", ascending=False
    ).head(10)

    body: list[list[Any]] = [
        [
            Paragraph("Merchant", styles["cell"]),
            Paragraph("Spent", styles["cell_right"]),
            Paragraph("Visits", styles["cell_right"]),
            Paragraph("Average", styles["cell_right"]),
        ]
    ]
    for name, row in top.iterrows():
        body.append(
            [
                Paragraph(str(name)[:42], styles["cell"]),
                Paragraph(rupees(row["sum"]), styles["cell_right"]),
                Paragraph(f"{int(row['count'])}", styles["cell_right"]),
                Paragraph(rupees(row["sum"] / row["count"]), styles["cell_right"]),
            ]
        )

    widths = [width * 0.46, width * 0.2, width * 0.14, width * 0.2]
    return [
        Paragraph("Top merchants", styles["h2"]),
        _table(body, widths, align_right=(1, 2, 3)),
    ]


def _recurring(data: ReportData, styles: dict[str, ParagraphStyle], width: float) -> list[Any]:
    if not data.recurring:
        return []

    payments = sorted(data.recurring, key=lambda p: p.yearly_cost, reverse=True)
    yearly = sum(p.yearly_cost for p in payments)

    body: list[list[Any]] = [
        [
            Paragraph("Merchant", styles["cell"]),
            Paragraph("Every", styles["cell"]),
            Paragraph("Amount", styles["cell_right"]),
            Paragraph("Per year", styles["cell_right"]),
            Paragraph("Next", styles["cell"]),
        ]
    ]
    for payment in payments:
        label = payment.merchant
        if payment.amount_changed:
            label += f" (was {rupees(payment.typical_amount)})"
        body.append(
            [
                Paragraph(label, styles["cell"]),
                Paragraph(payment.frequency, styles["cell"]),
                Paragraph(rupees(payment.latest_amount), styles["cell_right"]),
                Paragraph(rupees(payment.yearly_cost), styles["cell_right"]),
                Paragraph(payment.next_expected.strftime("%d %b"), styles["cell"]),
            ]
        )

    widths = [width * 0.33, width * 0.15, width * 0.17, width * 0.19, width * 0.16]
    return [
        Paragraph("Recurring payments", styles["h2"]),
        Paragraph(
            f"{len(payments)} recurring payments, committing "
            f"{rupees(yearly)} a year.",
            styles["body"],
        ),
        Spacer(1, 4),
        _table(body, widths, align_right=(2, 3)),
    ]


def _anomalies(data: ReportData, styles: dict[str, ParagraphStyle], width: float) -> list[Any]:
    month_ids = set(data.month_rows["txn_id"])
    flagged = [a for a in data.anomalies if a.txn_id in month_ids]
    if not flagged:
        return [
            Paragraph("Unusual activity", styles["h2"]),
            Paragraph(
                "Nothing unusual this month. Every transaction sits within the "
                "normal range for its category.",
                styles["body"],
            ),
        ]

    flagged = sorted(flagged, key=lambda a: a.score, reverse=True)[:12]

    body: list[list[Any]] = [
        [
            Paragraph("Date", styles["cell"]),
            Paragraph("Merchant", styles["cell"]),
            Paragraph("Amount", styles["cell_right"]),
            Paragraph("Why it was flagged", styles["cell"]),
        ]
    ]
    for anomaly in flagged:
        body.append(
            [
                Paragraph(anomaly.date.strftime("%d %b"), styles["cell"]),
                Paragraph(str(anomaly.merchant or "Unknown")[:28], styles["cell"]),
                Paragraph(rupees(anomaly.amount), styles["cell_right"]),
                Paragraph(anomaly.reason, styles["cell"]),
            ]
        )

    widths = [width * 0.1, width * 0.22, width * 0.15, width * 0.53]
    table = _table(body, widths, align_right=(2,))
    return [
        Paragraph("Unusual activity", styles["h2"]),
        Paragraph(
            "Flagged for a second look, not necessarily wrong. The reason each "
            "one was raised is given so it can be checked.",
            styles["note"],
        ),
        Spacer(1, 4),
        table,
    ]


def _budgets(data: ReportData, styles: dict[str, ParagraphStyle], width: float) -> list[Any]:
    if not data.budgets:
        return []

    body: list[list[Any]] = [
        [
            Paragraph("Category", styles["cell"]),
            Paragraph("Limit", styles["cell_right"]),
            Paragraph("Spent", styles["cell_right"]),
            Paragraph("Used", styles["cell_right"]),
            Paragraph("Status", styles["cell"]),
        ]
    ]
    for status in sorted(data.budgets, key=lambda s: s.percent_used, reverse=True):
        if status.is_over:
            verdict = f"Over by {rupees(-status.remaining)}"
        elif status.projected_over:
            verdict = f"On track for {rupees(status.projected)}"
        else:
            verdict = f"{rupees(status.remaining)} left"
        body.append(
            [
                Paragraph(status.category, styles["cell"]),
                Paragraph(rupees(status.limit), styles["cell_right"]),
                Paragraph(rupees(status.spent), styles["cell_right"]),
                Paragraph(f"{status.percent_used:.0f}%", styles["cell_right"]),
                Paragraph(verdict, styles["cell"]),
            ]
        )

    widths = [width * 0.26, width * 0.16, width * 0.16, width * 0.12, width * 0.3]
    return [
        Paragraph("Budgets", styles["h2"]),
        _table(body, widths, align_right=(1, 2, 3)),
    ]


def _forecast(data: ReportData, styles: dict[str, ParagraphStyle], width: float) -> list[Any]:
    forecast = data.forecast
    if forecast is None:
        return []

    parts = [
        Paragraph("What next month looks like", styles["h2"]),
        Paragraph(
            f"{forecast.month.strftime('%B %Y')} is forecast at "
            f"<b>{rupees(forecast.total)}</b>, likely between "
            f"{rupees(forecast.lower)} and {rupees(forecast.upper)}.",
            styles["body"],
        ),
    ]
    if forecast.caveat:
        parts.append(Spacer(1, 3))
        parts.append(Paragraph(forecast.caveat, styles["note"]))

    rising = forecast.rising(top=3)
    if rising:
        parts.append(Spacer(1, 4))
        parts.append(
            Paragraph(
                "Trending up: "
                + "; ".join(f"{c.category} ({rupees(c.predicted)})" for c in rising)
                + ".",
                styles["body"],
            )
        )

    beaten = [c for c in forecast.categories if not c.used_baseline]
    parts.append(Spacer(1, 4))
    parts.append(
        Paragraph(
            f"Each category was backtested against a moving-average baseline. "
            f"A different method was only adopted where it beat that baseline "
            f"by a clear margin, which happened for {len(beaten)} of "
            f"{len(forecast.categories)} categories.",
            styles["note"],
        )
    )
    return parts


def _footer(styles: dict[str, ParagraphStyle]) -> list[Any]:
    return [
        Spacer(1, 10),
        HRFlowable(width="100%", thickness=0.6, color=RULE, spaceAfter=6),
        Paragraph(
            "Categories are assigned by a merchant dictionary where the merchant "
            "is known and by a trained model otherwise, so a category can be "
            "wrong. Anything corrected in the app is treated as final and is "
            "never overwritten by a re-import.",
            styles["note"],
        ),
    ]


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #


def build_report(data: ReportData, destination: Path | BytesIO | str) -> Path | BytesIO:
    """Render the report to a file path or an in-memory buffer."""
    if isinstance(destination, str):
        destination = Path(destination)
    if isinstance(destination, Path):
        destination.parent.mkdir(parents=True, exist_ok=True)

    target = str(destination) if isinstance(destination, Path) else destination
    document = SimpleDocTemplate(
        target,
        pagesize=A4,
        leftMargin=PAGE_MARGIN,
        rightMargin=PAGE_MARGIN,
        topMargin=PAGE_MARGIN,
        bottomMargin=PAGE_MARGIN,
        title=f"Spending report - {data.month.strftime('%B %Y')}",
        author="Personal Finance Categorizer",
    )
    width = document.width
    styles = _styles()

    story: list[Any] = []
    story += _header(data, styles)
    story += _summary(data, styles, width)
    story += _categories(data, styles, width)

    merchants = _merchants(data, styles, width)
    if merchants:
        story.append(KeepTogether(merchants))

    anomalies = _anomalies(data, styles, width)
    if anomalies:
        story.append(PageBreak())
        story += anomalies

    for section in (_recurring, _budgets, _forecast):
        block = section(data, styles, width)
        if block:
            story.append(KeepTogether(block))

    story += _footer(styles)

    document.build(story)
    return destination


def report_from_transactions(
    df: pd.DataFrame,
    *,
    month: pd.Period | str | None = None,
    recurring: list | None = None,
    anomalies: list | None = None,
    budgets: list | None = None,
    forecast: Any = None,
    account_label: str = "",
) -> ReportData:
    """Assemble the report inputs, defaulting to the latest complete month.

    The current month is not used by default: a month that is only half over
    reads as a collapse in spending next to a full one.
    """
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.dropna(subset=["date"])
    if work.empty:
        raise ValueError("No dated transactions to report on")

    if month is None:
        periods = sorted(work["date"].dt.to_period("M").unique())
        this_month = pd.Period(pd.Timestamp.today(), freq="M")
        complete = [p for p in periods if p < this_month]
        chosen = complete[-1] if complete else periods[-1]
    elif isinstance(month, str):
        chosen = pd.Period(month, freq="M")
    else:
        chosen = month

    return ReportData(
        transactions=work,
        month=chosen,
        recurring=list(recurring or []),
        anomalies=list(anomalies or []),
        budgets=list(budgets or []),
        forecast=forecast,
        account_label=account_label,
    )


__all__ = [
    "ReportData",
    "build_report",
    "report_from_transactions",
    "rupees",
]
