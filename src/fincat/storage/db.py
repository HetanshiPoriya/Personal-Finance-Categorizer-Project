"""SQLite storage.

Local file, no server, no network - this holds a person's complete financial
history and has no business leaving their machine.

Upserts are keyed on ``txn_id``, so re-uploading an overlapping statement
updates rather than duplicates, and a user's own correction is never overwritten
by a fresh import.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from fincat.categorize.rules import MatchOn, UserRule
from fincat.config import load_settings
from fincat.schema import ALL_COLUMNS, SOURCE_USER, coerce_dtypes, ensure_columns

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
  txn_id          TEXT PRIMARY KEY,
  date            DATE NOT NULL,
  narration       TEXT NOT NULL,
  amount          REAL NOT NULL,
  direction       TEXT NOT NULL,
  balance         REAL,
  bank            TEXT,
  account_mask    TEXT,
  mode            TEXT,
  merchant        TEXT,
  merchant_raw    TEXT,
  upi_handle      TEXT,
  is_person       INTEGER,
  counterparty_ref TEXT,
  category        TEXT,
  category_source TEXT,
  confidence      REAL,
  is_recurring    INTEGER DEFAULT 0,
  is_anomaly      INTEGER DEFAULT 0,
  anomaly_reason  TEXT,
  uploaded_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_transactions_date ON transactions(date);
CREATE INDEX IF NOT EXISTS idx_transactions_category ON transactions(category);
CREATE INDEX IF NOT EXISTS idx_transactions_merchant ON transactions(merchant);

CREATE TABLE IF NOT EXISTS corrections (
  id            INTEGER PRIMARY KEY AUTOINCREMENT,
  txn_id        TEXT NOT NULL REFERENCES transactions(txn_id),
  old_category  TEXT,
  new_category  TEXT NOT NULL,
  corrected_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS user_rules (
  id        INTEGER PRIMARY KEY AUTOINCREMENT,
  match_on  TEXT NOT NULL,
  pattern   TEXT NOT NULL,
  category  TEXT NOT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(match_on, pattern)
);

CREATE TABLE IF NOT EXISTS budgets (
  category      TEXT PRIMARY KEY,
  monthly_limit REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS recurring (
  counterparty   TEXT PRIMARY KEY,
  merchant       TEXT,
  category       TEXT,
  frequency_days INTEGER,
  typical_amount REAL,
  latest_amount  REAL,
  next_expected  DATE,
  confidence     REAL
);
"""

#: Columns stored in the transactions table, in order.
_TXN_COLUMNS = tuple(c for c in ALL_COLUMNS)


@contextmanager
def connect(path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open the database, creating the schema if needed."""
    if path is None:
        path = load_settings().path("db")
    path = Path(path)
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(str(path))
    connection.row_factory = sqlite3.Row
    try:
        connection.executescript(SCHEMA)
        yield connection
        connection.commit()
    finally:
        connection.close()


@dataclass
class Database:
    """Everything the app reads and writes, in one place."""

    path: Path

    @classmethod
    def default(cls) -> Database:
        return cls(path=load_settings().path("db"))

    @classmethod
    def in_memory(cls) -> Database:
        return cls(path=Path(":memory:"))

    # -- transactions -------------------------------------------------------

    def save_transactions(self, df: pd.DataFrame) -> int:
        """Insert or update transactions, keyed on ``txn_id``.

        A row the user has corrected keeps its category: a re-import must not
        quietly undo the person's own edit.
        """
        if df.empty:
            return 0

        frame = ensure_columns(df.copy())
        frame = frame[list(_TXN_COLUMNS)]
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        for column in ("is_person", "is_recurring", "is_anomaly"):
            frame[column] = frame[column].map(
                lambda v: None if pd.isna(v) else int(bool(v))
            )
        frame = frame.astype(object).where(pd.notna(frame), None)

        placeholders = ", ".join("?" for _ in _TXN_COLUMNS)
        columns = ", ".join(_TXN_COLUMNS)
        # Everything except the category fields is refreshed from the import;
        # the category is only overwritten when the stored one was not a user
        # correction.
        updates = ", ".join(
            f"{c}=excluded.{c}"
            for c in _TXN_COLUMNS
            if c not in {"txn_id", "category", "category_source", "confidence"}
        )
        sql = f"""
            INSERT INTO transactions ({columns})
            VALUES ({placeholders})
            ON CONFLICT(txn_id) DO UPDATE SET
              {updates},
              category = CASE
                  WHEN transactions.category_source = '{SOURCE_USER}'
                  THEN transactions.category ELSE excluded.category END,
              category_source = CASE
                  WHEN transactions.category_source = '{SOURCE_USER}'
                  THEN transactions.category_source ELSE excluded.category_source END,
              confidence = CASE
                  WHEN transactions.category_source = '{SOURCE_USER}'
                  THEN transactions.confidence ELSE excluded.confidence END
        """

        rows = [tuple(row) for row in frame.itertuples(index=False, name=None)]
        with connect(self.path) as connection:
            connection.executemany(sql, rows)
        return len(rows)

    def load_transactions(
        self,
        *,
        start: str | None = None,
        end: str | None = None,
        categories: list[str] | None = None,
    ) -> pd.DataFrame:
        """Read transactions, optionally filtered."""
        clauses: list[str] = []
        params: list[Any] = []
        if start:
            clauses.append("date >= ?")
            params.append(start)
        if end:
            clauses.append("date <= ?")
            params.append(end)
        if categories:
            clauses.append(f"category IN ({', '.join('?' for _ in categories)})")
            params.extend(categories)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT {', '.join(_TXN_COLUMNS)} FROM transactions {where} ORDER BY date"

        with connect(self.path) as connection:
            frame = pd.read_sql_query(sql, connection, params=params)

        if frame.empty:
            from fincat.schema import empty_frame

            return empty_frame()

        for column in ("is_person", "is_recurring", "is_anomaly"):
            frame[column] = frame[column].map(
                lambda v: None if v is None or pd.isna(v) else bool(v)
            )
        return coerce_dtypes(frame)

    def count_transactions(self) -> int:
        with connect(self.path) as connection:
            return int(connection.execute("SELECT COUNT(*) FROM transactions").fetchone()[0])

    def clear_transactions(self) -> None:
        """Delete every transaction. Used by the 'start over' action."""
        with connect(self.path) as connection:
            connection.execute("DELETE FROM corrections")
            connection.execute("DELETE FROM transactions")

    # -- corrections --------------------------------------------------------

    def record_correction(
        self, txn_id: str, *, old_category: str | None, new_category: str
    ) -> None:
        """Log a correction and mark the transaction as user-categorized."""
        with connect(self.path) as connection:
            connection.execute(
                "INSERT INTO corrections (txn_id, old_category, new_category) VALUES (?, ?, ?)",
                (txn_id, old_category, new_category),
            )
            connection.execute(
                """
                UPDATE transactions
                   SET category = ?, category_source = ?, confidence = 1.0
                 WHERE txn_id = ?
                """,
                (new_category, SOURCE_USER, txn_id),
            )

    def load_corrections(self) -> pd.DataFrame:
        with connect(self.path) as connection:
            return pd.read_sql_query(
                "SELECT * FROM corrections ORDER BY corrected_at DESC", connection
            )

    def count_corrections(self) -> int:
        with connect(self.path) as connection:
            return int(connection.execute("SELECT COUNT(*) FROM corrections").fetchone()[0])

    def corrections_since_training(self, trained_at: str | None) -> int:
        """How many corrections arrived after the model was last trained.

        This is what drives the "retrain now" prompt: the model is stale in
        proportion to the corrections it has not seen.
        """
        if not trained_at:
            return self.count_corrections()
        with connect(self.path) as connection:
            return int(
                connection.execute(
                    "SELECT COUNT(*) FROM corrections WHERE corrected_at > ?",
                    (trained_at,),
                ).fetchone()[0]
            )

    # -- user rules ---------------------------------------------------------

    def save_rule(self, rule: UserRule) -> None:
        """Store a rule, replacing any existing rule with the same target."""
        with connect(self.path) as connection:
            connection.execute(
                """
                INSERT INTO user_rules (match_on, pattern, category)
                VALUES (?, ?, ?)
                ON CONFLICT(match_on, pattern) DO UPDATE SET category = excluded.category
                """,
                (rule.match_on.value, rule.normalized_pattern, rule.category),
            )

    def load_rules(self) -> list[UserRule]:
        with connect(self.path) as connection:
            rows = connection.execute(
                "SELECT id, match_on, pattern, category FROM user_rules ORDER BY id"
            ).fetchall()

        rules: list[UserRule] = []
        for row in rows:
            try:
                rules.append(
                    UserRule(
                        match_on=MatchOn.parse(row["match_on"]),
                        pattern=row["pattern"],
                        category=row["category"],
                        rule_id=row["id"],
                    )
                )
            except ValueError:
                # A rule whose category was removed from categories.yaml is
                # skipped rather than crashing the app on startup.
                continue
        return rules

    def delete_rule(self, rule_id: int) -> None:
        with connect(self.path) as connection:
            connection.execute("DELETE FROM user_rules WHERE id = ?", (rule_id,))

    # -- budgets ------------------------------------------------------------

    def save_budgets(self, budgets: dict[str, float]) -> None:
        with connect(self.path) as connection:
            connection.execute("DELETE FROM budgets")
            connection.executemany(
                "INSERT INTO budgets (category, monthly_limit) VALUES (?, ?)",
                [(category, float(limit)) for category, limit in budgets.items()],
            )

    def load_budgets(self) -> dict[str, float]:
        with connect(self.path) as connection:
            rows = connection.execute(
                "SELECT category, monthly_limit FROM budgets"
            ).fetchall()
        return {row["category"]: float(row["monthly_limit"]) for row in rows}

    # -- recurring ----------------------------------------------------------

    def save_recurring(self, recurring: list) -> None:
        with connect(self.path) as connection:
            connection.execute("DELETE FROM recurring")
            connection.executemany(
                """
                INSERT INTO recurring
                  (counterparty, merchant, category, frequency_days,
                   typical_amount, latest_amount, next_expected, confidence)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r.counterparty,
                        r.merchant,
                        r.category,
                        r.period_days,
                        r.typical_amount,
                        r.latest_amount,
                        r.next_expected.strftime("%Y-%m-%d"),
                        r.confidence,
                    )
                    for r in recurring
                ],
            )

    def load_recurring(self) -> pd.DataFrame:
        with connect(self.path) as connection:
            return pd.read_sql_query(
                "SELECT * FROM recurring ORDER BY latest_amount DESC", connection
            )

    # -- maintenance --------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        """Counts for the sidebar."""
        with connect(self.path) as connection:
            transactions = connection.execute(
                "SELECT COUNT(*) AS n, MIN(date) AS first, MAX(date) AS last FROM transactions"
            ).fetchone()
            corrections = connection.execute("SELECT COUNT(*) AS n FROM corrections").fetchone()
            rules = connection.execute("SELECT COUNT(*) AS n FROM user_rules").fetchone()
        return {
            "transactions": int(transactions["n"]),
            "first_date": transactions["first"],
            "last_date": transactions["last"],
            "corrections": int(corrections["n"]),
            "rules": int(rules["n"]),
        }

    def exists(self) -> bool:
        return self.path.is_file() or str(self.path) == ":memory:"


__all__ = ["SCHEMA", "Database", "connect"]
