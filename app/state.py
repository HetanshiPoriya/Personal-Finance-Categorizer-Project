"""Shared state and caching for the Streamlit app.

Each page needs the same things - the database, the categorizer, the analytics -
and recomputing them on every widget interaction would make the app unusable.
Streamlit's cache handles that, keyed on the data so results do not go stale.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from fincat.analytics.anomalies import detect_all, detect_monthly_anomalies
from fincat.analytics.budgets import build_alerts
from fincat.analytics.forecast import forecast_spending, month_to_date_pacing
from fincat.analytics.recurring import detect_recurring
from fincat.categorize.models import CategoryModel, load_default_model, model_dir
from fincat.categorize.predict import Categorizer
from fincat.config import load_categories, load_settings, project_root
from fincat.storage.db import Database

CURRENCY = "₹"


def rupees(amount: float | None, *, decimals: int = 0) -> str:
    """Format an amount the way an Indian statement would."""
    if amount is None or pd.isna(amount):
        return "-"
    return f"{CURRENCY}{amount:,.{decimals}f}"


def page_setup(title: str, icon: str = "💰") -> None:
    """Common page configuration."""
    st.set_page_config(page_title=f"{title} - Finance Categorizer", page_icon=icon, layout="wide")


@st.cache_resource
def get_database() -> Database:
    return Database.default()


@st.cache_resource(show_spinner=False)
def get_model() -> CategoryModel | None:
    """The trained categorizer.

    A fresh deployment has no model file - the trained model is 22 MB, which
    does not belong in git where it would be rewritten on every retrain. Since
    training takes about 13 seconds on the synthetic set, a missing model is
    trained once on startup rather than left absent: without it every unlisted
    merchant falls to the fallback category and the app looks broken for
    reasons that have nothing to do with the app.

    Saving is best effort. A hosted filesystem is often read only, and the
    in-memory model is cached for the life of the process either way.
    """
    model = load_default_model()
    if model is not None:
        return model

    if not load_settings().get("categorizer.bootstrap_on_first_run", True):
        return None

    from fincat.categorize.dataset import build_synthetic_dataset
    from fincat.categorize.models import train_model

    with st.spinner("First run: training the categorizer, about 15 seconds..."):
        dataset = build_synthetic_dataset(
            n_per_merchant=int(load_settings().get("categorizer.bootstrap_per_merchant", 8)),
            include_unknown_merchants=int(
                load_settings().get("categorizer.bootstrap_unknown_merchants", 5000)
            ),
        )
        model = train_model(dataset)

    # A hosted filesystem is often read only; the cached model still works.
    with contextlib.suppress(OSError):
        model.save(model_dir())
    return model


def get_categorizer() -> Categorizer:
    """A categorizer with the user's saved rules applied."""
    database = get_database()
    return Categorizer(model=get_model(), user_rules=database.load_rules())


@st.cache_data(show_spinner=False)
def load_transactions(_cache_key: int) -> pd.DataFrame:
    """Every stored transaction.

    ``_cache_key`` is the row count: it changes whenever data is imported or
    corrected, which invalidates the cache without hashing the whole table.
    """
    return get_database().load_transactions()


def transactions() -> pd.DataFrame:
    """The current transactions, cached against the stored row count."""
    database = get_database()
    return load_transactions(database.count_transactions() + database.count_corrections())


@dataclass
class Analytics:
    """Everything the analytics pages need, computed once."""

    recurring: list
    anomalies: list
    monthly_anomalies: list
    forecast: Any
    pacing: dict
    alerts: Any


@st.cache_data(show_spinner="Analysing your spending...")
def _compute_analytics(_cache_key: int, budgets_key: str) -> Analytics:
    df = transactions()
    _ = budgets_key  # part of the cache key, so budget edits refresh alerts

    if df.empty:
        from fincat.analytics.budgets import AlertBundle
        from fincat.analytics.forecast import SpendForecast

        return Analytics(
            recurring=[],
            anomalies=[],
            monthly_anomalies=[],
            forecast=SpendForecast(
                month=pd.Period(pd.Timestamp.today(), freq="M") + 1,
                total=0.0,
                lower=0.0,
                upper=0.0,
                caveat="Upload a statement to see a forecast.",
            ),
            pacing={},
            alerts=AlertBundle(),
        )

    budgets = get_database().load_budgets()
    recurring = detect_recurring(df)
    anomalies = detect_all(df)
    monthly = detect_monthly_anomalies(df)
    forecast = forecast_spending(df, recurring=recurring)
    pacing = month_to_date_pacing(df)
    alerts = build_alerts(
        df,
        budgets=budgets,
        recurring=recurring,
        anomalies=anomalies,
        forecast=forecast,
    )

    return Analytics(
        recurring=recurring,
        anomalies=anomalies,
        monthly_anomalies=monthly,
        forecast=forecast,
        pacing=pacing,
        alerts=alerts,
    )


def analytics() -> Analytics:
    database = get_database()
    budgets = database.load_budgets()
    budgets_key = ";".join(f"{k}={v}" for k, v in sorted(budgets.items()))
    key = database.count_transactions() + database.count_corrections()
    return _compute_analytics(key, budgets_key)


def clear_caches() -> None:
    """Drop cached data after an import or a correction."""
    st.cache_data.clear()


def reload_model() -> None:
    """Pick up a newly trained model."""
    get_model.clear()
    st.cache_data.clear()


def sidebar() -> None:
    """The sidebar shown on every page."""
    database = get_database()
    stats = database.stats()

    with st.sidebar:
        st.markdown("### Your data")
        if stats["transactions"] == 0:
            st.info("No transactions yet. Start on the **Upload** page.")
        else:
            st.metric("Transactions", f"{stats['transactions']:,}")
            if stats["first_date"] and stats["last_date"]:
                st.caption(f"{stats['first_date']} to {stats['last_date']}")
            if stats["corrections"]:
                st.caption(f"{stats['corrections']} corrections, {stats['rules']} rules")

        st.divider()

        model = get_model()
        if model is None:
            st.warning(
                "No trained model. Known merchants are still categorized by the "
                "dictionary; everything else needs review."
            )
            st.caption("Train it with: `python scripts/train_categorizer.py`")
        else:
            st.success(f"Model: {model.model_name}")
            pending = database.corrections_since_training(model.trained_at)
            threshold = int(load_settings().get("categorizer.retrain_after_corrections", 50))
            if pending >= threshold:
                st.warning(
                    f"{pending} corrections since training. Retraining would "
                    "pick them up."
                )
            elif pending:
                st.caption(f"{pending} corrections since training")

        st.divider()
        st.caption(
            "All processing happens on this machine. No statement data is sent "
            "anywhere."
        )


def sample_data_files() -> list[Path]:
    """The synthetic demo statements, if they have been generated."""
    directory = load_settings().path("sample_dir")
    if not directory.is_dir():
        return []
    return sorted(
        [p for p in directory.iterdir() if p.suffix.lower() in {".csv", ".pdf"}
         and "ground_truth" not in p.name]
    )


def category_options() -> list[str]:
    return load_categories().names


def link_to_page(page: str, label: str, icon: str = "") -> None:
    """A link to another page, which degrades to a caption if it cannot resolve.

    ``st.page_link`` resolves its path against the entrypoint script, so a link
    that works from Home raises when the same page is launched on its own with
    ``streamlit run app/pages/2_Transactions.py``. The link is a convenience;
    losing it should not take the page down with it.
    """
    try:
        st.page_link(page, label=label, icon=icon or None)
    except Exception:  # noqa: BLE001 - any resolution failure is non-fatal
        st.caption(f"{label} - open it from the sidebar.")


def empty_state(message: str) -> None:
    """A consistent prompt when a page has no data to show."""
    st.info(message)
    link_to_page("pages/1_Upload.py", "Go to Upload", "📤")


__all__ = [
    "CURRENCY",
    "Analytics",
    "analytics",
    "category_options",
    "clear_caches",
    "empty_state",
    "get_categorizer",
    "link_to_page",
    "get_database",
    "get_model",
    "model_dir",
    "page_setup",
    "project_root",
    "reload_model",
    "rupees",
    "sample_data_files",
    "sidebar",
    "transactions",
]
