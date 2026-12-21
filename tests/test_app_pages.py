"""Smoke tests for the Streamlit pages.

These do not check what a page looks like. They check that every page runs to
completion, twice: once against an empty database, where each page must show
its empty state rather than raise on a missing column, and once against a full
synthetic year, where the real analytics run.

A dashboard page fails in a way unit tests never catch - a column that is
computed in the pipeline but not stored, a dataclass field that was renamed -
and the failure only appears when the page is executed. Running every page in
CI is what keeps that from being discovered by the person using it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from fincat.analytics.anomalies import apply_to_frame, detect_all
from fincat.analytics.recurring import detect_recurring
from fincat.categorize.predict import Categorizer
from fincat.features.narration import add_features
from fincat.parsing.normalize import normalize
from fincat.storage.db import Database
from fincat.synthetic.statements import SyntheticProfile, generate_statement

APP = Path(__file__).resolve().parents[1] / "app"

PAGES = [
    APP / "Home.py",
    APP / "pages" / "1_Upload.py",
    APP / "pages" / "2_Transactions.py",
    APP / "pages" / "3_Categories.py",
    APP / "pages" / "4_Recurring.py",
    APP / "pages" / "5_Anomalies.py",
    APP / "pages" / "6_Forecast.py",
    APP / "pages" / "7_Budgets.py",
    APP / "pages" / "8_Model.py",
    APP / "pages" / "9_Ask.py",
    APP / "pages" / "10_Report.py",
]

PAGE_IDS = [page.stem for page in PAGES]


@pytest.fixture
def database(tmp_path, monkeypatch) -> Database:
    """Point the app at a throwaway database.

    Streamlit's resource cache lives for the process, not the test, so it has
    to be cleared or the second test reuses the first test's database and the
    'with data' cases silently run against an empty one.
    """
    import streamlit as st

    path = tmp_path / "app.db"
    monkeypatch.setattr(Database, "default", classmethod(lambda cls: Database(path=path)))
    st.cache_resource.clear()
    st.cache_data.clear()
    yield Database(path=path)
    st.cache_resource.clear()
    st.cache_data.clear()


@pytest.fixture
def populated(database) -> Database:
    """A year of synthetic transactions, fully processed."""
    raw = generate_statement(SyntheticProfile(months=12, seed=20261220))
    # The generator writes a raw statement; the ids and dtypes the rest of the
    # pipeline relies on are assigned by normalize, exactly as on import.
    frame, _warnings = normalize(raw)
    frame = add_features(frame)
    frame = Categorizer.load().categorize_frame(frame)

    recurring = detect_recurring(frame)
    if recurring:
        ids = {i for payment in recurring for i in payment.transaction_ids}
        frame["is_recurring"] = frame["txn_id"].isin(ids)
    frame = apply_to_frame(frame, detect_all(frame))

    database.save_transactions(frame)
    return database


def _run(page: Path) -> AppTest:
    app = AppTest.from_file(str(page), default_timeout=120)
    app.run()
    return app


def _assert_clean(app: AppTest, page: Path) -> None:
    if app.exception:
        messages = "\n".join(str(e.message) for e in app.exception)
        pytest.fail(f"{page.name} raised:\n{messages}")


@pytest.mark.parametrize("page", PAGES, ids=PAGE_IDS)
def test_page_runs_with_no_data(page, database):
    """Every page must cope with an empty database.

    This is the state on first launch, and the state after 'start over'. A page
    that raises here greets a new user with a stack trace.
    """
    app = _run(page)
    _assert_clean(app, page)


@pytest.mark.parametrize("page", PAGES, ids=PAGE_IDS)
def test_page_runs_with_a_year_of_data(page, populated):
    """Every page must run against a full year with the analytics live."""
    app = _run(page)
    _assert_clean(app, page)


def test_overview_shows_the_month_total(populated):
    app = _run(APP / "Home.py")
    _assert_clean(app, APP / "Home.py")
    # Something numeric must reach the page; an overview with no metrics means
    # the data never made it through.
    assert len(app.metric) > 0


def test_transactions_table_is_editable(populated):
    page = APP / "pages" / "2_Transactions.py"
    app = _run(page)
    _assert_clean(app, page)
    # The editable category column is the whole point of the page: without a
    # table there is no way to correct anything.
    assert len(app.dataframe) > 0


def test_empty_pages_do_not_pretend_to_have_data(database):
    """An empty page should say so, not render an empty chart."""
    page = APP / "pages" / "4_Recurring.py"
    app = _run(page)
    _assert_clean(app, page)
    said_something = bool(app.info) or bool(app.warning) or bool(app.success)
    assert said_something, "An empty page must explain why it is empty"
