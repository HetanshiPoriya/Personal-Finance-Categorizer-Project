"""Budgets page: set a monthly limit and see where it stands.

A budget is only useful part-way through a month if it accounts for where in
the month you are. Half the limit spent on the 5th and half spent on the 25th
are opposite situations, so the projection and the remaining daily allowance
matter more than the raw percentage.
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
import streamlit as st  # noqa: E402

from fincat.analytics.budgets import budget_status, load_budgets  # noqa: E402
from fincat.config import load_categories  # noqa: E402
from fincat.schema import DEBIT  # noqa: E402
from state import (  # noqa: E402
    analytics,
    clear_caches,
    empty_state,
    get_database,
    page_setup,
    rupees,
    sidebar,
    transactions,
)

page_setup("Budgets", "🎯")
sidebar()

st.title("Budgets")

frame = transactions()
if frame.empty:
    empty_state("No transactions yet. Upload a statement before setting budgets.")
    st.stop()

database = get_database()
catalogue = load_categories()
saved = database.load_budgets()

# Only consumption categories can be budgeted. A budget on Investments would
# punish saving, and a budget on Transfers would punish moving your own money.
budgetable = catalogue.expense_names


# --------------------------------------------------------------------------- #
# Suggest a starting point from actual history
# --------------------------------------------------------------------------- #

spend = frame[(frame["direction"] == DEBIT) & (frame["category"].isin(budgetable))].copy()
spend["month"] = spend["date"].dt.to_period("M")

complete_months = sorted(spend["month"].unique())[:-1] or sorted(spend["month"].unique())
typical = (
    spend[spend["month"].isin(complete_months)]
    .groupby(["month", "category"])["amount"]
    .sum()
    .groupby("category")
    .median()
    .round(-1)
)


# --------------------------------------------------------------------------- #
# Set the limits
# --------------------------------------------------------------------------- #

st.subheader("Monthly limits")
st.caption(
    "Leave a category at zero for no budget. The suggested figure is the median "
    "of your own complete months, so it is a limit you have actually lived "
    "within rather than an aspiration."
)

editor_rows = pd.DataFrame(
    {
        "Category": budgetable,
        "Monthly limit": [float(saved.get(name, 0.0)) for name in budgetable],
        "Your typical month": [float(typical.get(name, 0.0)) for name in budgetable],
    }
)

edited = st.data_editor(
    editor_rows,
    hide_index=True,
    use_container_width=True,
    column_config={
        "Category": st.column_config.TextColumn(disabled=True),
        "Monthly limit": st.column_config.NumberColumn(
            min_value=0.0, step=500.0, format="₹%.0f"
        ),
        "Your typical month": st.column_config.NumberColumn(
            format="₹%.0f",
            disabled=True,
            help="Median of your complete months, for reference",
        ),
    },
    key="budget_editor",
)

left, middle, _ = st.columns([1, 1, 2])

if left.button("Save budgets", type="primary"):
    new_budgets = {
        str(row["Category"]): float(row["Monthly limit"])
        for _, row in edited.iterrows()
        if float(row["Monthly limit"]) > 0
    }
    database.save_budgets(load_budgets(new_budgets))
    clear_caches()
    st.success(f"Saved {len(new_budgets)} budget(s).")
    st.rerun()

if middle.button("Use my typical month"):
    database.save_budgets(
        load_budgets(
            {
                str(row["Category"]): float(row["Your typical month"])
                for _, row in edited.iterrows()
                if float(row["Your typical month"]) > 0
            }
        )
    )
    clear_caches()
    st.success("Budgets set from your own spending history.")
    st.rerun()


# --------------------------------------------------------------------------- #
# Where each budget stands this month
# --------------------------------------------------------------------------- #

if not saved:
    st.info("Set at least one limit above to start tracking.")
    st.stop()

st.divider()
st.subheader("This month")

statuses = budget_status(frame, saved)
if not statuses:
    st.info("No spending recorded in any budgeted category this month yet.")
    st.stop()

total_limit = sum(s.limit for s in statuses)
total_spent = sum(s.spent for s in statuses)
total_projected = sum(s.projected for s in statuses)

headline = st.columns(4)
headline[0].metric("Budgeted", rupees(total_limit))
headline[1].metric(
    "Spent",
    rupees(total_spent),
    delta=f"{total_spent / total_limit:.0%} of budget" if total_limit else None,
    delta_color="off",
)
headline[2].metric(
    "Projected",
    rupees(total_projected),
    delta=rupees(total_projected - total_limit),
    delta_color="inverse",
    help="Where this month lands if the current daily rate continues",
)
headline[3].metric(
    "Over budget",
    sum(1 for s in statuses if s.is_over),
    help="Categories already past their limit",
)

st.caption(
    f"Day {statuses[0].days_elapsed} of the month, "
    f"{statuses[0].days_remaining} days left."
)

for status in sorted(statuses, key=lambda s: s.percent_used, reverse=True):
    with st.container(border=True):
        label, bar = st.columns([1, 3])
        label.markdown(f"**{status.category}**")
        label.caption(f"{rupees(status.spent)} of {rupees(status.limit)}")

        bar.progress(
            min(status.percent_used / 100, 1.0),
            text=f"{status.percent_used:.0f}% used",
        )

        if status.is_over:
            bar.error(
                f"Over by {rupees(-status.remaining)} with "
                f"{status.days_remaining} days still to go."
            )
        elif status.projected_over:
            bar.warning(
                f"On track to finish at {rupees(status.projected)}, which is "
                f"{rupees(status.projected - status.limit)} over. Keeping to "
                f"{rupees(status.daily_allowance)} a day for the rest of the "
                "month would bring it back inside the limit."
            )
        else:
            bar.caption(
                f"{rupees(status.remaining)} left, which is "
                f"{rupees(status.daily_allowance)} a day for the remaining "
                f"{status.days_remaining} days."
            )


# --------------------------------------------------------------------------- #
# Savings suggestions, which come out of the recurring analysis
# --------------------------------------------------------------------------- #

suggestions = analytics().alerts.by_kind("recurring")
if suggestions:
    st.divider()
    st.subheader("Where the easy savings are")
    for alert in suggestions:
        st.info(f"**{alert.title}**  \n{alert.message}")
