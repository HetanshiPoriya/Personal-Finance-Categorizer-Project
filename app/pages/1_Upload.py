"""Upload page: read statements, categorize them and store them.

The parsing summary is the important part of this page. Table extraction from a
bank PDF can fail quietly - a dropped row looks exactly like a row that was
never there - so the balance check result is shown prominently rather than
buried, and every warning the parser raised is listed.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
_APP = Path(__file__).resolve().parents[1]
if str(_APP) not in sys.path:
    sys.path.insert(0, str(_APP))

import streamlit as st  # noqa: E402

from fincat.analytics.anomalies import apply_to_frame, detect_all  # noqa: E402
from fincat.analytics.recurring import detect_recurring  # noqa: E402
from fincat.config import load_settings  # noqa: E402
from fincat.features.narration import add_features  # noqa: E402
from fincat.parsing.base import ParseError, PasswordRequiredError  # noqa: E402
from fincat.parsing.loader import load_statement  # noqa: E402
from state import (  # noqa: E402
    clear_caches,
    get_categorizer,
    get_database,
    page_setup,
    rupees,
    sample_data_files,
    sidebar,
)

page_setup("Upload", "📤")
sidebar()

st.title("Upload a statement")

# A public instance parses uploads on a filesystem its owner does not control,
# which is the one thing this project is built not to do. Saying so is the
# honest option; quietly accepting the file is not.
_PUBLIC = os.environ.get("FINCAT_PUBLIC_INSTANCE", "").strip().lower() in {
    "1",
    "true",
    "yes",
} or bool(load_settings().get("privacy.public_instance", False))

if _PUBLIC:
    st.error(
        "**This is a public demo. Do not upload a real bank statement.** "
        "Files uploaded here are parsed on a shared server whose filesystem "
        "nobody in this conversation controls. Use the synthetic demo "
        "statements below, and run the app locally if you want to use it on "
        "your own statements - it is three commands, and then nothing leaves "
        "your machine."
    )
else:
    st.caption(
        "PDF or CSV, from any of the supported banks. Files are read on this "
        "machine and never uploaded anywhere."
    )

database = get_database()


def _process(source, *, filename: str, password: str | None) -> None:
    """Parse, categorize, analyse and store one statement."""
    try:
        result = load_statement(source, filename=filename, password=password or None)
    except PasswordRequiredError as exc:
        st.error(str(exc))
        return
    except ParseError as exc:
        st.error(f"Could not read {filename}: {exc}")
        return

    if result.transactions.empty:
        st.warning(f"{filename}: no transactions were found.")
        return

    with st.status(f"Processing {filename}...", expanded=True) as status:
        st.write(f"Read {result.n_transactions} transactions from {result.bank}")

        frame = add_features(result.transactions)
        st.write("Extracted merchants and payment modes")

        frame = get_categorizer().categorize_frame(frame)
        st.write("Categorized")

        recurring = detect_recurring(frame)
        if recurring:
            recurring_ids = {i for payment in recurring for i in payment.transaction_ids}
            frame["is_recurring"] = frame["txn_id"].isin(recurring_ids)
            st.write(f"Found {len(recurring)} recurring payments")

        anomalies = detect_all(frame)
        frame = apply_to_frame(frame, anomalies)
        if anomalies:
            st.write(f"Flagged {len(anomalies)} unusual transactions")

        saved = database.save_transactions(frame)
        st.write(f"Saved {saved} transactions")
        status.update(label=f"{filename} processed", state="complete", expanded=False)

    # --- the summary the user needs to judge whether to trust the import ---
    start, end = result.date_range
    columns = st.columns(4)
    columns[0].metric("Transactions", result.n_transactions)
    columns[1].metric("Bank", result.bank)
    if start is not None and end is not None:
        columns[2].metric("Period", f"{start:%b %Y} - {end:%b %Y}")
    columns[3].metric(
        "Total spend",
        rupees(float(frame.loc[frame["direction"] == "DEBIT", "amount"].sum())),
    )

    if result.warnings:
        st.warning("Worth checking:")
        for warning in result.warnings:
            st.write(f"- {warning}")
    else:
        st.success(
            "Balance check passed: every row's running balance follows from the "
            "one before it, so no rows were dropped or duplicated."
        )

    clear_caches()


# --------------------------------------------------------------------------- #
# Upload
# --------------------------------------------------------------------------- #

uploaded = st.file_uploader(
    "Statements",
    type=["pdf", "csv", "tsv", "txt", "xlsx", "xlsm"],
    accept_multiple_files=True,
    help="Several files can be uploaded at once; overlapping months are deduplicated.",
)

password = st.text_input(
    "PDF password (if the statement is protected)",
    type="password",
    help=(
        "Indian e-statements are usually locked with a combination of your name, "
        "date of birth or customer ID. The password is used to open the file and "
        "is never stored."
    ),
)

if uploaded and st.button("Process statements", type="primary"):
    for file in uploaded:
        _process(file.getvalue(), filename=file.name, password=password)


# --------------------------------------------------------------------------- #
# Demo data
# --------------------------------------------------------------------------- #

st.divider()
st.subheader("Try it with demo data")
st.caption(
    "Fully synthetic statements: fabricated merchants, handles, names and "
    "amounts. Nothing here comes from a real account."
)

samples = sample_data_files()
if not samples:
    st.info(
        "No demo data generated yet. Run `python scripts/make_sample_data.py` "
        "to create it."
    )
else:
    choice = st.selectbox(
        "Demo statement",
        options=samples,
        format_func=lambda p: p.name,
    )
    if st.button("Load demo statement"):
        _process(str(choice), filename=choice.name, password=None)


# --------------------------------------------------------------------------- #
# Supported formats and housekeeping
# --------------------------------------------------------------------------- #

st.divider()

with st.expander("Which banks are supported?"):
    st.markdown(
        """
        **PDF statements** are recognised automatically for HDFC, SBI, ICICI,
        Axis and Kotak. Any other bank falls back to a generic parser that
        infers the layout from the shape of the rows - it usually works, and the
        balance check will tell you if it did not.

        **CSV and Excel** exports work for any bank: column names are matched by
        similarity, so `Withdrawal Amt.`, `Debit` and `Dr Amount` are all
        understood, and the account-holder preamble above the table is skipped.
        Spreadsheets must be `.xlsx` or `.xlsm`. The obsolete `.xls` format
        cannot be read - open it and save it as `.xlsx` or CSV first.

        **Password-protected PDFs** are supported. Enter the password above.
        """
    )

with st.expander("Start over"):
    st.caption(
        "Deletes every stored transaction and correction from the local "
        "database. Your statement files are untouched."
    )
    if st.button("Delete all stored data", type="secondary"):
        database.clear_transactions()
        clear_caches()
        st.success("All stored transactions deleted.")
        st.rerun()
