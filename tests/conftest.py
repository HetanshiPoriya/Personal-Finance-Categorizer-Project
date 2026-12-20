"""Shared pytest fixtures."""

from __future__ import annotations

import pandas as pd
import pytest

from fincat import config as cfg


@pytest.fixture(autouse=True)
def _fresh_config():
    """Each test sees configs loaded from disk, not a cache from an earlier test."""
    cfg.reload_all()
    yield
    cfg.reload_all()


@pytest.fixture
def categories():
    return cfg.load_categories()


@pytest.fixture
def merchants():
    return cfg.load_merchants()


@pytest.fixture
def settings():
    return cfg.load_settings()


@pytest.fixture
def sample_rows() -> pd.DataFrame:
    """A tiny, schema-valid statement used across parsing tests."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-12-01", "2026-12-03", "2026-12-05"]),
            "narration": [
                "UPI/DR/412345678901/SWIGGY/YESB/swiggy.food@ybl/Payment",
                "POS 4321XXXX DMART AVENUE SUPERMARKETS",
                "NETFLIX.COM",
            ],
            "amount": [450.0, 2310.5, 649.0],
            "direction": ["DEBIT", "DEBIT", "DEBIT"],
            "balance": [23550.0, 21239.5, 20590.5],
            "bank": ["HDFC", "HDFC", "HDFC"],
            "account_mask": ["XXXX1234"] * 3,
        }
    )
