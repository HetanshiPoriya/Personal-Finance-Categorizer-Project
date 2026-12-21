"""Anomalies page: what looks unusual, and why.

Every flag on this page carries the reason that produced it. An alert a person
cannot check is an alert they learn to ignore, so the number, the comparison it
was made against and the detector that raised it are all shown, along with a
way to say it was fine.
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

from fincat.config import load_settings  # noqa: E402
from fincat.privacy import anonymize_frame  # noqa: E402
from fincat.schema import DEBIT  # noqa: E402
from state import (  # noqa: E402
    analytics,
    empty_state,
    page_setup,
    rupees,
    sidebar,
    transactions,
)

page_setup("Anomalies", "🚨")
sidebar()

st.title("Unusual activity")

frame = transactions()
if frame.empty:
    empty_state("No transactions yet. Upload a statement to check for unusual activity.")
    st.stop()

result = analytics()
anomalies = result.anomalies
monthly = result.monthly_anomalies
CHART_COLOURS = px.colors.qualitative.Set2

KIND_LABELS = {
    "amount": "Unusually large for its category",
    "new_merchant": "First time at this merchant",
    "multivariate": "Unusual combination of amount, category and timing",
    "monthly_total": "Monthly total out of line",
}

if not anomalies and not monthly:
    st.success(
        "Nothing unusual found. Every transaction sits within the normal range "
        "for its category, and no monthly total is out of line."
    )
    st.stop()


# --------------------------------------------------------------------------- #
# Headline
# --------------------------------------------------------------------------- #

flagged_total = sum(a.amount for a in anomalies)
columns = st.columns(4)
columns[0].metric("Flagged transactions", len(anomalies))
columns[1].metric("Value flagged", rupees(flagged_total))
columns[2].metric("Months out of line", len(monthly))
columns[3].metric(
    "Share of all transactions",
    f"{len(anomalies) / max(len(frame), 1):.1%}",
    help="If this climbs much above a few percent the thresholds are too tight "
    "to be useful. They live in configs/settings.yaml.",
)


# --------------------------------------------------------------------------- #
# Transaction anomalies, each with its reason
# --------------------------------------------------------------------------- #

if anomalies:
    st.divider()
    st.subheader("Flagged transactions")

    kinds_present = sorted({a.kind for a in anomalies})
    chosen_kinds = st.multiselect(
        "Kind of flag",
        options=kinds_present,
        format_func=lambda k: KIND_LABELS.get(k, k),
        placeholder="All kinds",
    )
    shown = [a for a in anomalies if not chosen_kinds or a.kind in chosen_kinds]
    shown = sorted(shown, key=lambda a: a.score, reverse=True)

    st.caption(
        f"{len(shown)} flagged, strongest first. Nothing here is necessarily "
        "wrong - these are the transactions worth a second look."
    )

    for anomaly in shown[:40]:
        with st.container(border=True):
            head, body = st.columns([1, 4])
            head.metric(anomaly.date.strftime("%d %b"), rupees(anomaly.amount))
            body.markdown(
                f"**{anomaly.merchant or 'Unknown merchant'}** · {anomaly.category}  \n"
                f"{anomaly.reason}  \n"
                f"<span style='color:#888;font-size:0.85em'>{anomaly.narration}</span>",
                unsafe_allow_html=True,
            )
            detail = st.columns([2, 2, 1])
            detail[0].caption(f"Detector: {KIND_LABELS.get(anomaly.kind, anomaly.kind)}")
            detail[1].caption(f"Score: {anomaly.score:.2f}")
            if anomaly.details:
                with detail[2].popover("Numbers"):
                    st.json(anomaly.details)

    if len(shown) > 40:
        st.caption(f"{len(shown) - 40} more not shown. Narrow the filter to see them.")

    flags = pd.DataFrame(
        {
            "date": [a.date.date() for a in anomalies],
            "merchant": [a.merchant for a in anomalies],
            "category": [a.category for a in anomalies],
            "amount": [a.amount for a in anomalies],
            "kind": [a.kind for a in anomalies],
            "reason": [a.reason for a in anomalies],
            "score": [a.score for a in anomalies],
            "narration": [a.narration for a in anomalies],
        }
    )

    anonymize_flags = st.checkbox(
        "Remove identifying details",
        value=bool(load_settings().get("privacy.anonymize_on_export", True)),
        help=(
            "A flagged transfer to an individual carries their name in the "
            "narration. This takes those out and leaves the amounts, dates and "
            "reasons intact."
        ),
        key="anonymize_anomaly_export",
    )

    export_flags = flags
    if anonymize_flags:
        # is_person is not carried on an Anomaly, so recover it from the frame
        # the flags were computed from, matched on the narration.
        person_by_narration = (
            frame.set_index("narration")["is_person"].to_dict()
            if "is_person" in frame.columns
            else {}
        )
        export_flags = flags.assign(
            is_person=flags["narration"].map(person_by_narration).fillna(False)
        )
        export_flags, flag_report = anonymize_frame(export_flags, rehash_ids=False)
        export_flags = export_flags.drop(columns=["is_person"])
        st.caption(flag_report.summary())

    st.download_button(
        "Download all flags as CSV",
        data=export_flags.to_csv(index=False).encode("utf-8"),
        file_name="anomalies-anonymized.csv" if anonymize_flags else "anomalies.csv",
        mime="text/csv",
    )


# --------------------------------------------------------------------------- #
# Monthly totals
# --------------------------------------------------------------------------- #

if monthly:
    st.divider()
    st.subheader("Months out of line")
    st.caption(
        "A single large purchase does not move a category much; a habit does. "
        "The current month is excluded, because a month that is only half over "
        "always looks low."
    )

    for item in monthly:
        st.warning(
            f"**{item.category}, {item.month.strftime('%B %Y')}** - "
            f"{rupees(item.amount)} against a usual {rupees(item.typical_amount)}. "
            f"{item.reason}"
        )

        history = frame[
            (frame["category"] == item.category) & (frame["direction"] == DEBIT)
        ].copy()
        history["month"] = history["date"].dt.to_period("M")
        series = history.groupby("month")["amount"].sum().reset_index()
        series["month"] = series["month"].dt.to_timestamp()
        series["flagged"] = series["month"].dt.to_period("M") == item.month

        figure = px.bar(
            series,
            x="month",
            y="amount",
            color="flagged",
            color_discrete_map={True: CHART_COLOURS[1], False: CHART_COLOURS[0]},
            labels={"amount": "Spent", "month": ""},
        )
        figure.add_hline(
            y=item.typical_amount,
            line_dash="dot",
            annotation_text="usual",
            annotation_position="top left",
        )
        figure.update_layout(
            height=260,
            showlegend=False,
            margin={"t": 10, "b": 10, "l": 10, "r": 10},
            xaxis_title=None,
        )
        st.plotly_chart(
            figure,
            use_container_width=True,
            key=f"monthly_{item.category}_{item.month}",
        )


# --------------------------------------------------------------------------- #
# How the detection works
# --------------------------------------------------------------------------- #

st.divider()
with st.expander("How these flags are produced"):
    st.markdown(
        """
        **Unusually large for its category.** Each category's amounts get a
        robust z-score: the distance from the median, divided by the median
        absolute deviation rather than the standard deviation. The ordinary
        standard deviation is inflated by the very outlier being looked for, so
        one large transaction raises the bar enough to hide the next one.
        Amounts are compared on a log scale, because spending is
        multiplicative - a 2,000 rupee restaurant bill is unusual in a way that
        a 2,000 rupee rent payment is not.

        **First time at this merchant.** A large payment to a merchant with no
        history is flagged. Small first-time payments are not: trying a new
        coffee shop is not an event.

        **Unusual combination.** An Isolation Forest over amount, category,
        hour, day of week and payment mode, which catches transactions that are
        unremarkable on every single axis but odd taken together. It only runs
        once there are enough rows to learn a shape from.

        **Monthly total out of line.** A category's monthly total against its
        own history, which catches a drift that no single transaction reveals.

        Thresholds are in `configs/settings.yaml`. Raising them means fewer,
        more certain flags; lowering them means catching more at the cost of
        noise. A detector that flags everything tells you nothing.
        """
    )
