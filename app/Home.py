"""Overview page: this month at a glance.

The entry point of the dashboard. It answers the three questions a person
actually opens the app for - what did I spend, is anything wrong, and what is
coming - before offering any detail.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running with `streamlit run app/Home.py` from a source checkout.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from fincat.analytics.budgets import Severity  # noqa: E402
from fincat.config import load_categories  # noqa: E402
from fincat.schema import CREDIT, DEBIT  # noqa: E402
from state import (  # noqa: E402
    analytics,
    empty_state,
    link_to_page,
    page_setup,
    rupees,
    sidebar,
    transactions,
)

CHART_COLOURS = px.colors.qualitative.Set2

page_setup("Overview", "💰")
sidebar()

st.title("Personal Finance Categorizer")
st.caption(
    "Parsed from your own statements, categorized locally. Nothing leaves this machine."
)

df = transactions()

if df.empty:
    empty_state(
        "No transactions yet. Upload a bank or UPI statement, or load the "
        "synthetic demo data, to get started."
    )
    st.stop()

results = analytics()
categories = load_categories()


# --------------------------------------------------------------------------- #
# Alerts first: they are the reason to open the app
# --------------------------------------------------------------------------- #

if len(results.alerts):
    st.subheader("Needs your attention")
    for alert in results.alerts.top(4):
        if alert.severity is Severity.URGENT:
            st.error(f"**{alert.title}** - {alert.message}")
        elif alert.severity is Severity.WARNING:
            st.warning(f"**{alert.title}** - {alert.message}")
        else:
            st.info(f"**{alert.title}** - {alert.message}")
    st.divider()


# --------------------------------------------------------------------------- #
# This month versus last
# --------------------------------------------------------------------------- #

df = df.copy()
df["month"] = df["date"].dt.to_period("M")
months = sorted(df["month"].unique())
this_month = months[-1]
last_month = months[-2] if len(months) > 1 else None


def _spend(period: pd.Period) -> float:
    rows = df[(df["month"] == period) & (df["direction"] == DEBIT)]
    # Transfers and investments are not consumption.
    rows = rows[rows["category"].map(lambda c: categories.kind_of(str(c)) == "EXPENSE")]
    return float(rows["amount"].sum())


def _income(period: pd.Period) -> float:
    rows = df[(df["month"] == period) & (df["direction"] == CREDIT)]
    rows = rows[rows["category"] == "Income"]
    return float(rows["amount"].sum())


spend_now = _spend(this_month)
spend_before = _spend(last_month) if last_month is not None else 0.0
income_now = _income(this_month)

st.subheader(f"{this_month.strftime('%B %Y')}")

columns = st.columns(4)
columns[0].metric(
    "Spent",
    rupees(spend_now),
    delta=(
        f"{(spend_now - spend_before) / spend_before:+.0%} vs last month"
        if spend_before
        else None
    ),
    delta_color="inverse",
)
columns[1].metric("Income", rupees(income_now))
columns[2].metric(
    "Saved",
    rupees(income_now - spend_now),
    delta=(
        f"{(income_now - spend_now) / income_now:.0%} of income" if income_now else None
    ),
)

pacing = results.pacing
if pacing and pacing.get("days_elapsed"):
    columns[3].metric(
        "At this pace",
        rupees(pacing["projected_total"]),
        help=(
            f"{rupees(pacing['spent_so_far'])} in {pacing['days_elapsed']} days, "
            f"projected over {pacing['days_in_month']}. Rent and subscriptions "
            "land early in the month, so early in the month this overstates it."
        ),
    )

if last_month is None:
    st.caption("Only one month of data so far, so there is nothing to compare against.")


# --------------------------------------------------------------------------- #
# Where the money went
# --------------------------------------------------------------------------- #

st.divider()
left, right = st.columns([1, 1])

expense_rows = df[
    (df["direction"] == DEBIT)
    & df["category"].map(lambda c: categories.kind_of(str(c)) == "EXPENSE")
]

with left:
    st.subheader("Where it went this month")
    month_rows = expense_rows[expense_rows["month"] == this_month]
    by_category = (
        month_rows.groupby("category")["amount"].sum().sort_values(ascending=False)
    )

    if by_category.empty:
        st.caption("No spending recorded this month yet.")
    else:
        top = by_category.head(6)
        if len(by_category) > 6:
            top = pd.concat([top, pd.Series({"Everything else": by_category[6:].sum()})])

        figure = px.pie(
            values=top.to_numpy(),
            names=top.index.tolist(),
            hole=0.55,
            color_discrete_sequence=CHART_COLOURS,
        )
        figure.update_traces(
            textposition="outside",
            texttemplate="%{label}<br>%{percent}",
            hovertemplate="%{label}: ₹%{value:,.0f}<extra></extra>",
        )
        figure.update_layout(
            showlegend=False, margin={"t": 10, "b": 10, "l": 10, "r": 10}, height=360
        )
        st.plotly_chart(figure, use_container_width=True)

with right:
    st.subheader("Daily spending")
    daily = (
        expense_rows[expense_rows["month"] == this_month]
        .groupby(expense_rows["date"].dt.date)["amount"]
        .sum()
        .reset_index()
    )
    daily.columns = ["date", "amount"]

    if daily.empty:
        st.caption("No spending recorded this month yet.")
    else:
        figure = px.bar(daily, x="date", y="amount", color_discrete_sequence=[CHART_COLOURS[0]])
        figure.update_layout(
            margin={"t": 10, "b": 10, "l": 10, "r": 10},
            height=360,
            xaxis_title=None,
            yaxis_title=None,
        )
        figure.update_traces(hovertemplate="%{x}: ₹%{y:,.0f}<extra></extra>")
        st.plotly_chart(figure, use_container_width=True)


# --------------------------------------------------------------------------- #
# Trend across months
# --------------------------------------------------------------------------- #

st.divider()
st.subheader("Monthly trend by category")

trend = (
    expense_rows.groupby(["month", "category"])["amount"].sum().reset_index()
)
if trend.empty or trend["month"].nunique() < 2:
    st.caption("At least two months of data are needed to show a trend.")
else:
    trend["month"] = trend["month"].astype(str)
    # Keep the chart legible: the long tail becomes one band.
    totals = trend.groupby("category")["amount"].sum().sort_values(ascending=False)
    keep = set(totals.head(7).index)
    trend["category"] = trend["category"].where(
        trend["category"].isin(keep), "Everything else"
    )
    trend = trend.groupby(["month", "category"], as_index=False)["amount"].sum()

    figure = px.bar(
        trend,
        x="month",
        y="amount",
        color="category",
        color_discrete_sequence=CHART_COLOURS,
    )
    figure.update_layout(
        barmode="stack",
        margin={"t": 10, "b": 10, "l": 10, "r": 10},
        height=420,
        xaxis_title=None,
        yaxis_title=None,
        legend_title=None,
    )
    figure.update_traces(hovertemplate="%{x} %{fullData.name}: ₹%{y:,.0f}<extra></extra>")
    st.plotly_chart(figure, use_container_width=True)


# --------------------------------------------------------------------------- #
# Top merchants
# --------------------------------------------------------------------------- #

st.divider()
left, right = st.columns([1, 1])

with left:
    st.subheader("Top merchants this month")
    merchants = (
        expense_rows[
            (expense_rows["month"] == this_month)
            & ~expense_rows["merchant"].isin(["PERSON", "ATM WITHDRAWAL", ""])
        ]
        .groupby("merchant")
        .agg(spent=("amount", "sum"), visits=("amount", "size"))
        .sort_values("spent", ascending=False)
        .head(8)
    )
    if merchants.empty:
        st.caption("No merchant spending this month yet.")
    else:
        st.dataframe(
            merchants.reset_index().rename(
                columns={"merchant": "Merchant", "spent": "Spent", "visits": "Payments"}
            ),
            hide_index=True,
            use_container_width=True,
            column_config={
                "Spent": st.column_config.NumberColumn(format="₹%,.0f"),
            },
        )

with right:
    st.subheader("Next month's forecast")
    forecast = results.forecast
    st.metric(
        forecast.month.strftime("%B %Y"),
        rupees(forecast.total),
        help="Recurring payments are added exactly; the rest is forecast.",
    )
    st.caption(f"Likely range: {rupees(forecast.lower)} to {rupees(forecast.upper)}")
    if forecast.caveat:
        st.caption(f":grey[{forecast.caveat}]")
    link_to_page("pages/6_Forecast.py", "See the full forecast", "📈")
