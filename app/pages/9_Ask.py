"""Ask page: questions about the transactions, in plain English.

Every answer shows the filter it came from. A number with no visible derivation
is worth less than no number at all, because it cannot be checked and will be
believed anyway.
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

import streamlit as st  # noqa: E402

from fincat.ask import EXAMPLE_QUESTIONS, ask  # noqa: E402
from state import (  # noqa: E402
    empty_state,
    page_setup,
    sidebar,
    transactions,
)

page_setup("Ask", "💬")
sidebar()

st.title("Ask a question")

frame = transactions()
if frame.empty:
    empty_state("No transactions yet. Upload a statement before asking questions.")
    st.stop()

if "ask_question" not in st.session_state:
    st.session_state.ask_question = ""

st.caption("Questions about a category, a merchant and a time period.")

columns = st.columns(4)
for index, example in enumerate(EXAMPLE_QUESTIONS[:4]):
    if columns[index].button(example, use_container_width=True, key=f"example_{index}"):
        st.session_state.ask_question = example

question = st.text_input(
    "Your question",
    key="ask_question",
    placeholder="How much did I spend on groceries last month?",
)

if question:
    answer = ask(frame, question)

    if not answer.understood:
        st.warning(answer.text)
        for note in answer.notes:
            st.caption(note)
    else:
        st.subheader(answer.text)
        for note in answer.notes:
            st.caption(note)

        if answer.query:
            with st.expander("The query this ran"):
                st.code(answer.query, language="python")
                st.caption(
                    f"Computed from {answer.n:,} transactions. The table below "
                    "is every row that matched, so the figure can be checked "
                    "against it."
                )

        if answer.table is not None and not answer.table.empty:
            st.dataframe(
                answer.table,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Amount": st.column_config.NumberColumn(format="₹%.2f"),
                },
            )

st.divider()

with st.expander("What can be asked"):
    st.markdown(
        """
        | Ask about | Examples |
        | --- | --- |
        | A category | groceries, food, rent, transport, bills, subscriptions, health, EMIs, investments |
        | A merchant | any merchant in your statements, or in the dictionary |
        | A period | last month, this month, November, November 2026, last 3 months, last 30 days, this year |
        | A measure | how much, how many, average, largest, break down |

        Questions are read by an explicit grammar rather than sent to a
        language model. That is a deliberate trade: the range of questions is
        narrower, but your narrations never leave this machine, the same
        question always gives the same answer, and a question that cannot be
        read gets told so rather than answered from a misreading.

        "Spending" means consumption, so an investment or a transfer to your
        own savings is not counted - unless the question names that category,
        in which case it is what was asked for. This is the same rule the rest
        of the dashboard uses, so the figures here agree with it.
        """
    )
