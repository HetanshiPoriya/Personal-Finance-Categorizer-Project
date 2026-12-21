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

import sys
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


class TestModelBootstrap:
    """A fresh deployment has no model file.

    The trained model is 22 MB and is not in git, so a deployed app starts
    without one. Without the bootstrap every unlisted merchant falls to the
    fallback category and the app looks broken for reasons unrelated to the
    app, so this path is worth a test even though it never runs locally.
    """

    def test_a_missing_model_is_trained_rather_than_left_absent(self, monkeypatch, tmp_path):
        import streamlit as st

        import fincat.categorize.models as models_module

        sys.path.insert(0, str(APP))
        import state

        monkeypatch.setattr(state, "load_default_model", lambda: None)
        monkeypatch.setattr(state, "model_dir", lambda: tmp_path / "models")
        # Keep the test quick: the bootstrap size is a setting for this reason.
        monkeypatch.setattr(
            state,
            "load_settings",
            lambda: _Settings({"categorizer.bootstrap_unknown_merchants": 400,
                               "categorizer.bootstrap_per_merchant": 3}),
        )
        st.cache_resource.clear()
        try:
            model = state.get_model()
        finally:
            st.cache_resource.clear()

        assert isinstance(model, models_module.CategoryModel)
        assert len(model.classes) >= 2
        # Saved where it can be picked up next time, when the filesystem allows.
        assert (tmp_path / "models").is_dir()

    def test_the_bootstrap_can_be_turned_off(self, monkeypatch):
        import streamlit as st

        sys.path.insert(0, str(APP))
        import state

        monkeypatch.setattr(state, "load_default_model", lambda: None)
        monkeypatch.setattr(
            state,
            "load_settings",
            lambda: _Settings({"categorizer.bootstrap_on_first_run": False}),
        )
        st.cache_resource.clear()
        try:
            assert state.get_model() is None
        finally:
            st.cache_resource.clear()


class _Settings:
    """Minimal stand-in for the settings object, for the bootstrap tests."""

    def __init__(self, values: dict):
        self._values = values

    def get(self, path: str, default=None):
        return self._values.get(path, default)


class TestPublicInstanceNotice:
    """A public deployment must warn before it accepts an upload.

    The app's premise is that financial data stays on the owner's machine. A
    hosted instance breaks that for anyone who uploads a real statement to it,
    so the notice is a correctness requirement, not decoration.
    """

    PAGE = APP / "pages" / "1_Upload.py"

    def test_no_warning_on_a_local_instance(self, database, monkeypatch):
        monkeypatch.delenv("FINCAT_PUBLIC_INSTANCE", raising=False)
        app = _run(self.PAGE)
        _assert_clean(app, self.PAGE)
        assert not any("public demo" in str(e.value).lower() for e in app.error)

    def test_the_environment_variable_turns_the_warning_on(self, database, monkeypatch):
        monkeypatch.setenv("FINCAT_PUBLIC_INSTANCE", "true")
        app = _run(self.PAGE)
        _assert_clean(app, self.PAGE)
        warnings = " ".join(str(e.value).lower() for e in app.error)
        assert "do not upload a real bank statement" in warnings

    def test_the_setting_turns_the_warning_on(self, database, monkeypatch):
        import fincat.config as cfg

        monkeypatch.delenv("FINCAT_PUBLIC_INSTANCE", raising=False)
        real = cfg.load_settings()

        class _Public:
            def get(self, path, default=None):
                if path == "privacy.public_instance":
                    return True
                return real.get(path, default)

            def path(self, name):
                return real.path(name)

        monkeypatch.setattr(cfg, "load_settings", lambda: _Public())
        app = _run(self.PAGE)
        _assert_clean(app, self.PAGE)
        assert any("public demo" in str(e.value).lower() for e in app.error)
