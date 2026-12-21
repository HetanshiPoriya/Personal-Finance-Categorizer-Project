"""Categories page: where the money goes, and how it changed.

Comparison is the point. A category total on its own says nothing; the same
total against last month, against this person's own average, and broken down
by merchant is what makes it actionable.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
_APP = Path(__file__).resolve().parents[1]
if str(_APP) not in sys.path:
    sys.path.insert(0, str(_APP))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from fincat.config import load_categories  # noqa: E402
from fincat.schema import DEBIT  # noqa: E402
from state import (  # noqa: E402
    empty_state,
    page_setup,
    rupees,
    sidebar,
    transactions,
)

page_setup("Categories", "🧭")
sidebar()

st.title("Categories")

frame = transactions()
if frame.empty:
    empty_state("No transactions yet. Upload a statement to see your categories.")
    st.stop()

catalogue = load_categories()
CHART_COLOURS = px.colors.qualitative.Set2


def _is_expense(name: object) -> bool:
    """True only for consumption categories.

    Investments and transfers to people are money that moved, not money
    spent; counting them would make every month look like a disaster.
    """
    if not isinstance(name, str):
        return False
    category = catalogue.get(name)
    return bool(category and category.is_expense)

spend = frame[
    (frame["direction"] == DEBIT)
    & (frame["category"].map(_is_expense))
].copy()

if spend.empty:
    st.info("No spending transactions found.")
    st.stop()

spend["month"] = spend["date"].dt.to_period("M")
months = sorted(spend["month"].unique())


# --------------------------------------------------------------------------- #
# Month picker
# --------------------------------------------------------------------------- #

labels = {month: month.strftime("%B %Y") for month in months}
chosen_label = st.selectbox(
    "Month",
    options=[labels[m] for m in reversed(months)] + ["All time"],
    index=0,
)

if chosen_label == "All time":
    current = spend
    previous = None
    heading = "All time"
else:
    chosen = next(m for m in months if labels[m] == chosen_label)
    current = spend[spend["month"] == chosen]
    earlier = [m for m in months if m < chosen]
    previous = spend[spend["month"] == earlier[-1]] if earlier else None
    heading = chosen_label


# --------------------------------------------------------------------------- #
# Breakdown, with the comparison that gives it meaning
# --------------------------------------------------------------------------- #

totals = (
    current.groupby("category")["amount"]
    .agg(["sum", "count"])
    .rename(columns={"sum": "amount", "count": "transactions"})
    .sort_values("amount", ascending=False)
)

if previous is not None and not previous.empty:
    before = previous.groupby("category")["amount"].sum()
    totals["previous"] = totals.index.map(before).astype(float)
    totals["change"] = totals["amount"] - totals["previous"].fillna(0.0)
else:
    totals["previous"] = pd.NA
    totals["change"] = pd.NA

total_spend = float(totals["amount"].sum())
st.subheader(f"{heading}: {rupees(total_spend)}")

left, right = st.columns([3, 2])

with left:
    figure = px.bar(
        totals.reset_index(),
        x="amount",
        y="category",
        orientation="h",
        color_discrete_sequence=[CHART_COLOURS[0]],
        labels={"amount": "Spent", "category": ""},
    )
    figure.update_traces(hovertemplate="%{y}: ₹%{x:,.0f}<extra></extra>")
    figure.update_layout(
        height=max(320, 32 * len(totals)),
        margin={"t": 10, "b": 10, "l": 10, "r": 10},
        yaxis={"categoryorder": "total ascending"},
        xaxis_title=None,
    )
    st.plotly_chart(figure, use_container_width=True)

with right:
    table = pd.DataFrame(
        {
            "Category": totals.index,
            "Spent": totals["amount"].map(rupees),
            "Share": (totals["amount"] / total_spend).map(lambda v: f"{v:.0%}"),
            "vs previous": totals["change"].map(
                lambda v: "-" if pd.isna(v) else f"{'+' if v >= 0 else '-'}{rupees(abs(v))}"
            ),
            "Count": totals["transactions"],
        }
    )
    st.dataframe(table, hide_index=True, use_container_width=True, height=max(320, 32 * len(totals)))

if previous is not None and not previous.empty:
    moved = totals["change"].dropna()
    if not moved.empty:
        biggest = moved.abs().idxmax()
        delta = float(moved.loc[biggest])
        verb = "more" if delta > 0 else "less"
        st.caption(
            f"Biggest change: {rupees(abs(delta))} {verb} on {biggest} than the previous month."
        )


# --------------------------------------------------------------------------- #
# Trend per category
# --------------------------------------------------------------------------- #

st.divider()
st.subheader("Trend")

tracked = st.multiselect(
    "Categories to plot",
    options=list(totals.index),
    default=list(totals.index[:4]),
    placeholder="Pick one or more categories",
)

if tracked:
    series = (
        spend[spend["category"].isin(tracked)]
        .groupby(["month", "category"])["amount"]
        .sum()
        .reset_index()
    )
    series["month"] = series["month"].dt.to_timestamp()
    figure = px.line(
        series,
        x="month",
        y="amount",
        color="category",
        markers=True,
        color_discrete_sequence=CHART_COLOURS,
        labels={"amount": "Spent", "month": "", "category": ""},
    )
    figure.update_layout(
        height=380,
        margin={"t": 10, "b": 10, "l": 10, "r": 10},
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.2},
    )
    st.plotly_chart(figure, use_container_width=True)

    if len(months) >= 3:
        monthly = series.pivot_table(
            index="month", columns="category", values="amount", aggfunc="sum"
        ).fillna(0.0)
        latest = monthly.iloc[-1]
        average = monthly.iloc[:-1].mean()
        notes = []
        for category in tracked:
            if category not in monthly.columns or average.get(category, 0) <= 0:
                continue
            ratio = latest[category] / average[category]
            if ratio >= 1.25:
                notes.append(f"{category} is {ratio:.1f}x its usual monthly level")
            elif ratio <= 0.6:
                notes.append(f"{category} is well below its usual level")
        if notes:
            st.caption("Latest month: " + "; ".join(notes) + ".")
else:
    st.caption("Select at least one category to see its trend.")


# --------------------------------------------------------------------------- #
# Drill down into one category
# --------------------------------------------------------------------------- #

st.divider()
st.subheader("Inside a category")

focus = st.selectbox("Category", options=list(totals.index))
detail = current[current["category"] == focus]

if detail.empty:
    st.info(f"No {focus} transactions in {heading}.")
else:
    merchants = (
        detail.assign(name=detail["merchant"].fillna(detail["counterparty_ref"]).fillna("Unknown"))
        .groupby("name")["amount"]
        .agg(["sum", "count"])
        .sort_values("sum", ascending=False)
    )
    columns = st.columns(3)
    columns[0].metric("Spent", rupees(float(detail["amount"].sum())))
    columns[1].metric("Transactions", len(detail))
    columns[2].metric("Largest", rupees(float(detail["amount"].max())))

    st.dataframe(
        pd.DataFrame(
            {
                "Merchant": merchants.index,
                "Spent": merchants["sum"].map(rupees),
                "Transactions": merchants["count"],
                "Average": (merchants["sum"] / merchants["count"]).map(rupees),
            }
        ),
        hide_index=True,
        use_container_width=True,
    )
