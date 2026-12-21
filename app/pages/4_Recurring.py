"""Recurring page: subscriptions, bills and what is due next.

The two things worth knowing about a subscription are what it costs over a
year - a 649 rupee monthly charge is 7,788 a year, which reads very
differently - and whether the price went up quietly.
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

from fincat.analytics.recurring import (  # noqa: E402
    missed_payments,
    total_yearly_subscriptions,
    upcoming_payments,
)
from state import (  # noqa: E402
    analytics,
    empty_state,
    page_setup,
    rupees,
    sidebar,
    transactions,
)

page_setup("Recurring", "🔁")
sidebar()

st.title("Recurring payments")

frame = transactions()
if frame.empty:
    empty_state("No transactions yet. Upload a statement to find your subscriptions.")
    st.stop()

recurring = analytics().recurring
if not recurring:
    st.info(
        "No recurring payments detected yet. Detection needs at least three "
        "payments to the same merchant at a regular interval, so a few months "
        "of statements are usually required."
    )
    st.stop()

today = pd.Timestamp.today().normalize()
CHART_COLOURS = px.colors.qualitative.Set2


# --------------------------------------------------------------------------- #
# The number that matters
# --------------------------------------------------------------------------- #

yearly = total_yearly_subscriptions(recurring)
monthly = sum(p.latest_amount for p in recurring if p.period_days <= 31)

columns = st.columns(4)
columns[0].metric("Recurring payments", len(recurring))
columns[1].metric("Committed per year", rupees(yearly))
columns[2].metric("Monthly commitments", rupees(monthly))
columns[3].metric(
    "Price changes",
    sum(1 for p in recurring if p.amount_changed),
    help="Subscriptions whose latest charge differs from what you used to pay",
)


# --------------------------------------------------------------------------- #
# Due soon, and anything that did not arrive
# --------------------------------------------------------------------------- #

upcoming = upcoming_payments(recurring, within_days=30, today=today)
missed = missed_payments(recurring, today=today)

left, right = st.columns(2)

with left:
    st.subheader("Due in the next 30 days")
    if not upcoming:
        st.caption("Nothing expected in the next 30 days.")
    else:
        st.dataframe(
            pd.DataFrame(
                {
                    "Merchant": [p.merchant for p in upcoming],
                    "Expected": [p.next_expected.strftime("%d %b") for p in upcoming],
                    "In days": [(p.next_expected - today).days for p in upcoming],
                    "Amount": [rupees(p.latest_amount) for p in upcoming],
                }
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(f"Total due: {rupees(sum(p.latest_amount for p in upcoming))}")

with right:
    st.subheader("Did not arrive")
    if not missed:
        st.caption("Every expected payment has arrived.")
    else:
        for payment in missed:
            overdue = (today - payment.next_expected).days
            st.warning(
                f"**{payment.merchant}** - {rupees(payment.latest_amount)} was "
                f"expected on {payment.next_expected:%d %b}, {overdue} days ago. "
                "Either the subscription was cancelled, or the payment failed."
            )


# --------------------------------------------------------------------------- #
# Price rises
# --------------------------------------------------------------------------- #

repriced = [p for p in recurring if p.amount_changed]
if repriced:
    st.divider()
    st.subheader("Prices that changed")
    for payment in repriced:
        delta = payment.latest_amount - payment.typical_amount
        direction = "increased" if delta > 0 else "decreased"
        percent = abs(delta) / payment.typical_amount * 100 if payment.typical_amount else 0
        st.info(
            f"**{payment.merchant}** {direction} from "
            f"{rupees(payment.typical_amount)} to {rupees(payment.latest_amount)} "
            f"({percent:.0f}%). Over a year that is "
            f"{rupees(abs(delta) * (365 / max(payment.period_days, 1)))} "
            f"{'more' if delta > 0 else 'less'}."
        )


# --------------------------------------------------------------------------- #
# Everything, with the evidence behind each detection
# --------------------------------------------------------------------------- #

st.divider()
st.subheader("All recurring payments")

table = pd.DataFrame(
    {
        "Merchant": [p.merchant for p in recurring],
        "Category": [p.category for p in recurring],
        "Frequency": [p.frequency for p in recurring],
        "Amount": [p.latest_amount for p in recurring],
        "Per year": [p.yearly_cost for p in recurring],
        "Payments seen": [p.occurrences for p in recurring],
        "Since": [p.first_seen.strftime("%b %Y") for p in recurring],
        "Next": [p.next_expected.strftime("%d %b %Y") for p in recurring],
        "Confidence": [p.confidence for p in recurring],
    }
).sort_values("Per year", ascending=False)

st.dataframe(
    table,
    hide_index=True,
    use_container_width=True,
    column_config={
        "Amount": st.column_config.NumberColumn(format="₹%.0f"),
        "Per year": st.column_config.NumberColumn(format="₹%.0f"),
        "Confidence": st.column_config.ProgressColumn(
            min_value=0.0,
            max_value=1.0,
            format="%.2f",
            help="How regular the dates and amounts are. Lower means the "
            "schedule wobbled and the next date is a looser estimate.",
        ),
    },
)

figure = px.bar(
    table.head(12),
    x="Per year",
    y="Merchant",
    orientation="h",
    color="Category",
    color_discrete_sequence=CHART_COLOURS,
    labels={"Per year": "Yearly cost"},
)
figure.update_layout(
    height=max(300, 34 * min(len(table), 12)),
    margin={"t": 10, "b": 10, "l": 10, "r": 10},
    yaxis={"categoryorder": "total ascending", "title": None},
    legend={"orientation": "h", "y": -0.2, "title": None},
)
st.plotly_chart(figure, use_container_width=True)


# --------------------------------------------------------------------------- #
# Why a payment was called recurring
# --------------------------------------------------------------------------- #

st.divider()
with st.expander("How a payment is identified as recurring"):
    st.markdown(
        """
        A merchant's payments are grouped by amount first, because a merchant
        can be both a subscription and an occasional purchase - a Jio recharge
        and a Jio handset are the same payee. Within each group the detector
        looks for the longest run of payments that land on roughly the same day
        of consecutive months, or at a steady 7, 14, 30, 90 or 365 day gap.

        A run is only accepted when the amounts are stable enough: the
        coefficient of variation must stay under the configured limit. That is
        what separates a subscription from a merchant you happen to visit every
        month. The confidence shown is how tight the dates and amounts are, so
        a payment at 0.6 is worth checking before trusting its next date.

        Payments are matched by resolved merchant name rather than by UPI
        handle, because several providers generate a fresh handle for each
        payment - matching on the handle splits one subscription into a dozen
        unrelated charges.
        """
    )

chosen = st.selectbox("Inspect a payment", options=[p.merchant for p in recurring])
payment = next(p for p in recurring if p.merchant == chosen)
history = frame[frame["txn_id"].isin(payment.transaction_ids)].sort_values("date")

st.caption(
    f"{payment.occurrences} payments, {payment.frequency}, "
    f"amount variation {payment.amount_variation:.1%}"
    + (f", usually on day {payment.day_of_month} of the month" if payment.day_of_month else "")
)
st.dataframe(
    pd.DataFrame(
        {
            "Date": history["date"].dt.date,
            "Narration": history["narration"],
            "Amount": history["amount"].map(rupees),
        }
    ),
    hide_index=True,
    use_container_width=True,
)
