"""Report page: export a month as a PDF.

The report is built from the same analytics the dashboard displays, so the
figures agree. Two code paths that each compute "last month's spending" their
own way is a bug waiting for someone to notice they disagree.
"""

from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
_APP = Path(__file__).resolve().parents[1]
if str(_APP) not in sys.path:
    sys.path.insert(0, str(_APP))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from fincat.analytics.budgets import budget_status  # noqa: E402
from fincat.report.monthly import build_report, report_from_transactions  # noqa: E402
from state import (  # noqa: E402
    analytics,
    empty_state,
    get_database,
    page_setup,
    rupees,
    sidebar,
    transactions,
)

page_setup("Report", "📄")
sidebar()

st.title("Monthly report")

frame = transactions()
if frame.empty:
    empty_state("No transactions yet. Upload a statement before exporting a report.")
    st.stop()

database = get_database()
result = analytics()

months = sorted(frame["date"].dt.to_period("M").unique(), reverse=True)
this_month = pd.Period(pd.Timestamp.today(), freq="M")

st.caption(
    "A one-page summary of a month: what was spent and on what, the top "
    "merchants, anything unusual with the reason it was flagged, the recurring "
    "commitments, and next month's forecast."
)

chosen = st.selectbox(
    "Month",
    options=months,
    format_func=lambda p: p.strftime("%B %Y") + (" (incomplete)" if p == this_month else ""),
    index=1 if len(months) > 1 and months[0] == this_month else 0,
)

if chosen == this_month:
    st.warning(
        "This month is not over. Its totals will read low against a complete "
        "month, and the comparison with the previous month is not like for "
        "like."
    )

rows = frame[frame["date"].dt.to_period("M") == chosen]
account = ""
if "bank" in frame.columns and not frame["bank"].isna().all():
    banks = sorted(frame["bank"].dropna().unique())
    masks = sorted(frame["account_mask"].dropna().unique()) if "account_mask" in frame else []
    account = " / ".join(banks)
    if len(masks) == 1:
        account += f" {masks[0]}"

preview = st.columns(4)
preview[0].metric("Transactions", f"{len(rows):,}")
preview[1].metric(
    "Spent", rupees(float(rows.loc[rows["direction"] == "DEBIT", "amount"].sum()))
)
preview[2].metric(
    "Flagged",
    sum(1 for a in result.anomalies if a.txn_id in set(rows["txn_id"])),
)
preview[3].metric("Recurring payments", len(result.recurring))

include = st.multiselect(
    "Include",
    options=["Recurring payments", "Unusual activity", "Budgets", "Forecast"],
    default=["Recurring payments", "Unusual activity", "Budgets", "Forecast"],
)

if st.button("Build the report", type="primary"):
    budgets = database.load_budgets()
    statuses = budget_status(frame, budgets) if budgets and "Budgets" in include else []

    data = report_from_transactions(
        frame,
        month=chosen,
        recurring=result.recurring if "Recurring payments" in include else [],
        anomalies=result.anomalies if "Unusual activity" in include else [],
        budgets=statuses,
        forecast=result.forecast if "Forecast" in include else None,
        account_label=account,
    )

    buffer = BytesIO()
    build_report(data, buffer)
    buffer.seek(0)

    st.success(f"Report for {chosen.strftime('%B %Y')} is ready.")
    st.download_button(
        "Download the PDF",
        data=buffer.getvalue(),
        file_name=f"spending-report-{chosen.strftime('%Y-%m')}.pdf",
        mime="application/pdf",
        type="primary",
    )

st.divider()
with st.expander("What the report leaves out, and why"):
    st.markdown(
        """
        The report carries no account number beyond the masked last four
        digits, and no running balance. It is the document most likely to be
        forwarded to someone - an accountant, a partner, a landlord - so it
        contains what is needed to understand the month and nothing that would
        matter if it ended up somewhere unintended.

        Categories are stated as assigned, including the ones the model is
        unsure about. The alternative is to quietly omit the uncertain rows,
        which would make the totals wrong in a way nobody could see.
        """
    )
