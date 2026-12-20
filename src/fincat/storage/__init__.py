"""Local storage: transactions, corrections, user rules and budgets."""

from __future__ import annotations

from fincat.storage.db import Database, connect

__all__ = ["Database", "connect"]
