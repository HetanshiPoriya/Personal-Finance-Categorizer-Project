"""Transactions page: browse, filter and correct.

This is where the model gets better. Every category shown is editable, and a
correction is written to the database immediately, logged for retraining, and
optionally turned into a rule that catches the same merchant from now on.

The review queue is ordered by confidence, lowest first, so that correcting a
handful of rows fixes the cases the model is actually unsure about rather than
a random sample.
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

from fincat.categorize.rules import MatchOn, UserRule  # noqa: E402
from fincat.config import load_settings  # noqa: E402
from fincat.privacy import anonymize_frame  # noqa: E402
from fincat.schema import CREDIT, DEBIT, SOURCE_USER  # noqa: E402
from state import (  # noqa: E402
    category_options,
    clear_caches,
    empty_state,
    get_database,
    page_setup,
    rupees,
    sidebar,
    transactions,
)

page_setup("Transactions", "📋")
sidebar()

st.title("Transactions")

frame = transactions()
if frame.empty:
    empty_state("No transactions yet. Upload a statement to get started.")
    st.stop()

database = get_database()
categories = category_options()

# "Needs review" is not stored: it is a view of the confidence against the
# current threshold, so lowering the threshold immediately shrinks the queue
# instead of needing every row re-categorized.
_THRESHOLD = float(load_settings().get("categorizer.confidence_threshold", 0.70))
frame = frame.assign(
    needs_review=(frame["confidence"].fillna(0.0) < _THRESHOLD)
    & (frame["category_source"] != SOURCE_USER)
)


# --------------------------------------------------------------------------- #
# Filters
# --------------------------------------------------------------------------- #

with st.expander("Filters", expanded=True):
    row = st.columns([2, 2, 1, 1])

    min_date = frame["date"].min().date()
    max_date = frame["date"].max().date()
    period = row[0].date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    chosen_categories = row[1].multiselect(
        "Categories",
        options=sorted(frame["category"].dropna().unique()),
        placeholder="All categories",
    )
    direction = row[2].radio("Direction", ["All", "Spend", "Income"], horizontal=False)
    search = row[3].text_input("Search", placeholder="merchant or text")

    flags = st.multiselect(
        "Show only",
        options=["Needs review", "Flagged as unusual", "Recurring", "Corrected by me"],
        placeholder="No extra filter",
    )

view = frame.copy()

if isinstance(period, tuple) and len(period) == 2:
    start, end = period
    view = view[
        (view["date"] >= pd.Timestamp(start)) & (view["date"] <= pd.Timestamp(end))
    ]
if chosen_categories:
    view = view[view["category"].isin(chosen_categories)]
if direction == "Spend":
    view = view[view["direction"] == DEBIT]
elif direction == "Income":
    view = view[view["direction"] == CREDIT]
if search:
    needle = search.strip().lower()
    haystack = (
        view["narration"].fillna("").str.lower()
        + " "
        + view["merchant"].fillna("").str.lower()
    )
    view = view[haystack.str.contains(needle, regex=False)]

if "Needs review" in flags:
    view = view[view["needs_review"].fillna(False).astype(bool)]
if "Flagged as unusual" in flags:
    view = view[view["is_anomaly"].fillna(False).astype(bool)]
if "Recurring" in flags:
    view = view[view["is_recurring"].fillna(False).astype(bool)]
if "Corrected by me" in flags:
    view = view[view["category_source"] == SOURCE_USER]

if view.empty:
    st.warning("No transactions match these filters.")
    st.stop()


# --------------------------------------------------------------------------- #
# Summary of the filtered slice
# --------------------------------------------------------------------------- #

spend = float(view.loc[view["direction"] == DEBIT, "amount"].sum())
income = float(view.loc[view["direction"] == CREDIT, "amount"].sum())
summary = st.columns(4)
summary[0].metric("Transactions", f"{len(view):,}")
summary[1].metric("Spent", rupees(spend))
summary[2].metric("Received", rupees(income))
summary[3].metric("Average spend", rupees(spend / max((view["direction"] == DEBIT).sum(), 1)))


# --------------------------------------------------------------------------- #
# The editable table
# --------------------------------------------------------------------------- #

st.caption(
    "Change any category directly in the table, then press Save. Corrections "
    "are kept when you re-import the same statement and are used the next time "
    "the model is trained."
)

SORT_OPTIONS = {
    "Newest first": ("date", False),
    "Oldest first": ("date", True),
    "Largest amount": ("amount", False),
    "Least confident first": ("confidence", True),
}
sort_choice = st.selectbox("Sort by", list(SORT_OPTIONS), index=0)
sort_column, ascending = SORT_OPTIONS[sort_choice]
view = view.sort_values(sort_column, ascending=ascending, na_position="last")

display = pd.DataFrame(
    {
        "txn_id": view["txn_id"],
        "Date": view["date"].dt.date,
        "Narration": view["narration"],
        "Merchant": view["merchant"].fillna(""),
        "Amount": view.apply(
            lambda r: r["amount"] if r["direction"] == CREDIT else -r["amount"], axis=1
        ),
        "Category": view["category"],
        "Source": view["category_source"].fillna(""),
        "Confidence": view["confidence"],
        "Review": view["needs_review"].fillna(False).astype(bool),
        "Unusual": view["is_anomaly"].fillna(False).astype(bool),
    }
)

edited = st.data_editor(
    display,
    hide_index=True,
    use_container_width=True,
    height=520,
    column_config={
        "txn_id": None,
        "Date": st.column_config.DateColumn(width="small"),
        "Narration": st.column_config.TextColumn(width="large", disabled=True),
        "Merchant": st.column_config.TextColumn(width="medium", disabled=True),
        "Amount": st.column_config.NumberColumn(format="₹%.2f", disabled=True),
        "Category": st.column_config.SelectboxColumn(options=categories, required=True),
        "Source": st.column_config.TextColumn(
            width="small",
            disabled=True,
            help="RULE = merchant dictionary or your own rule, MODEL = predicted, USER = corrected by you",
        ),
        "Confidence": st.column_config.ProgressColumn(
            min_value=0.0, max_value=1.0, format="%.2f", width="small"
        ),
        "Review": st.column_config.CheckboxColumn(
            width="small", disabled=True, help="The model was not confident enough to be trusted"
        ),
        "Unusual": st.column_config.CheckboxColumn(width="small", disabled=True),
    },
    disabled=["Date"],
    key="transaction_editor",
)

changed = edited[edited["Category"].values != display["Category"].values]

left, right = st.columns([1, 3])
also_rule = right.checkbox(
    "Also create a rule for the merchant",
    value=True,
    help=(
        "A rule categorizes every future transaction from the same merchant "
        "without asking the model, so one correction fixes the whole series."
    ),
)

if left.button(
    f"Save {len(changed)} correction{'s' if len(changed) != 1 else ''}",
    type="primary",
    disabled=changed.empty,
):
    merchants_ruled: set[str] = set()
    for _, row in changed.iterrows():
        original = display.loc[display["txn_id"] == row["txn_id"], "Category"].iloc[0]
        database.record_correction(
            row["txn_id"],
            old_category=None if pd.isna(original) else str(original),
            new_category=str(row["Category"]),
        )
        merchant = str(row["Merchant"] or "").strip()
        if also_rule and merchant and merchant not in merchants_ruled:
            database.save_rule(
                UserRule(
                    match_on=MatchOn.MERCHANT,
                    pattern=merchant,
                    category=str(row["Category"]),
                )
            )
            merchants_ruled.add(merchant)

    clear_caches()
    message = f"Saved {len(changed)} correction(s)."
    if merchants_ruled:
        message += f" Added rules for {len(merchants_ruled)} merchant(s)."
    st.success(message)
    st.rerun()


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #

st.divider()

anonymize = st.checkbox(
    "Remove identifying details",
    value=bool(load_settings().get("privacy.anonymize_on_export", True)),
    help=(
        "Takes out the narration for person-to-person transfers, masks personal "
        "UPI handles, replaces people's names with pseudonyms, and clears "
        "reference numbers and the account mask. Amounts, dates and categories "
        "are kept. Turn it off to export your own data in full."
    ),
)

export = view
if anonymize:
    export, anonymization = anonymize_frame(view)
    st.caption(anonymization.summary())

st.download_button(
    "Download this view as CSV",
    data=export.to_csv(index=False).encode("utf-8"),
    file_name="transactions-anonymized.csv" if anonymize else "transactions.csv",
    mime="text/csv",
    help=(
        "The rows shown above, with identifying details removed."
        if anonymize
        else "Exactly the rows shown above, with every column."
    ),
)
