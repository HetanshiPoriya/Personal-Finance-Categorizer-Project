"""Tests for the SQLite storage layer.

The behaviour that matters most here is the upsert: re-importing a statement
that overlaps a previous one must refresh the row without undoing a category
the user corrected by hand. Losing a correction is worse than losing the
import, because the user cannot tell it happened.
"""

from __future__ import annotations

import pandas as pd
import pytest

from fincat.analytics.recurring import RecurringPayment
from fincat.categorize.rules import MatchOn, UserRule
from fincat.schema import SOURCE_MODEL, SOURCE_RULE, SOURCE_USER, make_txn_id
from fincat.storage.db import Database, connect


def _frame(rows: list[dict]) -> pd.DataFrame:
    """Build a transaction frame with deterministic ids."""
    for row in rows:
        row.setdefault("balance", None)
        row.setdefault("account_mask", "1234")
        row.setdefault("bank", "HDFC")
        row.setdefault("txn_id", make_txn_id(
            date=row["date"],
            amount=row["amount"],
            narration=row["narration"],
            balance=row["balance"],
            account_mask=row["account_mask"],
        ))
    return pd.DataFrame(rows)


@pytest.fixture
def db(tmp_path) -> Database:
    """A real file-backed database.

    ``:memory:`` is deliberately not used: every method opens its own
    connection, so an in-memory database would be thrown away between calls
    and the tests would pass without testing persistence.
    """
    return Database(path=tmp_path / "test.db")


@pytest.fixture
def two_rows() -> pd.DataFrame:
    return _frame(
        [
            {
                "date": "2026-11-05",
                "narration": "UPI-SWIGGY-swiggy@hdfcbank",
                "amount": 420.0,
                "direction": "DEBIT",
                "category": "Food & dining",
                "category_source": SOURCE_RULE,
                "confidence": 0.95,
            },
            {
                "date": "2026-11-07",
                "narration": "NEFT SALARY ACME",
                "amount": 95000.0,
                "direction": "CREDIT",
                "category": "Income",
                "category_source": SOURCE_RULE,
                "confidence": 0.99,
            },
        ]
    )


class TestSchema:
    def test_connect_creates_every_table(self, tmp_path):
        with connect(tmp_path / "fresh.db") as connection:
            names = {
                row["name"]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
        assert {"transactions", "corrections", "user_rules", "budgets", "recurring"} <= names

    def test_connect_creates_the_parent_directory(self, tmp_path):
        target = tmp_path / "nested" / "deeper" / "app.db"
        with connect(target):
            pass
        assert target.is_file()

    def test_schema_is_reapplied_without_error(self, tmp_path):
        path = tmp_path / "twice.db"
        with connect(path):
            pass
        with connect(path) as connection:
            assert connection.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0


class TestSaveAndLoad:
    def test_round_trip(self, db, two_rows):
        assert db.save_transactions(two_rows) == 2
        loaded = db.load_transactions()
        assert len(loaded) == 2
        assert set(loaded["narration"]) == set(two_rows["narration"])

    def test_empty_frame_saves_nothing(self, db):
        assert db.save_transactions(pd.DataFrame()) == 0
        assert db.count_transactions() == 0

    def test_loading_an_empty_database_returns_the_full_schema(self, db):
        loaded = db.load_transactions()
        assert loaded.empty
        # Callers index these columns unconditionally, so they must exist even
        # when there is nothing to show.
        for column in ("date", "amount", "category", "narration", "direction"):
            assert column in loaded.columns

    def test_dates_come_back_as_timestamps(self, db, two_rows):
        db.save_transactions(two_rows)
        loaded = db.load_transactions()
        assert pd.api.types.is_datetime64_any_dtype(loaded["date"])

    def test_booleans_come_back_as_booleans(self, db, two_rows):
        two_rows = two_rows.copy()
        two_rows["is_recurring"] = [True, False]
        db.save_transactions(two_rows)
        loaded = db.load_transactions().sort_values("date")
        assert list(loaded["is_recurring"]) == [True, False]

    def test_missing_booleans_stay_missing(self, db, two_rows):
        db.save_transactions(two_rows)
        loaded = db.load_transactions()
        # Never imported, so "not recurring" would be a claim the data does
        # not support.
        assert loaded["is_recurring"].isna().all()

    def test_rows_are_ordered_by_date(self, db, two_rows):
        db.save_transactions(two_rows.iloc[::-1])
        loaded = db.load_transactions()
        assert loaded["date"].is_monotonic_increasing

    def test_clear_removes_everything(self, db, two_rows):
        db.save_transactions(two_rows)
        db.clear_transactions()
        assert db.count_transactions() == 0


class TestFilters:
    @pytest.fixture
    def many(self, db) -> Database:
        db.save_transactions(
            _frame(
                [
                    {
                        "date": f"2026-{month:02d}-10",
                        "narration": f"PURCHASE {month}",
                        "amount": 100.0 * month,
                        "direction": "DEBIT",
                        "category": "Shopping" if month % 2 else "Groceries",
                    }
                    for month in range(1, 13)
                ]
            )
        )
        return db

    def test_start_filter(self, many):
        loaded = many.load_transactions(start="2026-10-01")
        assert len(loaded) == 3

    def test_end_filter(self, many):
        loaded = many.load_transactions(end="2026-03-31")
        assert len(loaded) == 3

    def test_date_window(self, many):
        loaded = many.load_transactions(start="2026-04-01", end="2026-06-30")
        assert len(loaded) == 3

    def test_category_filter(self, many):
        loaded = many.load_transactions(categories=["Groceries"])
        assert len(loaded) == 6
        assert set(loaded["category"]) == {"Groceries"}

    def test_filters_combine(self, many):
        loaded = many.load_transactions(
            start="2026-01-01", end="2026-06-30", categories=["Shopping"]
        )
        assert len(loaded) == 3


class TestUpsert:
    def test_reimporting_the_same_statement_does_not_duplicate(self, db, two_rows):
        db.save_transactions(two_rows)
        db.save_transactions(two_rows)
        assert db.count_transactions() == 2

    def test_reimport_refreshes_non_category_fields(self, db, two_rows):
        db.save_transactions(two_rows)
        updated = two_rows.copy()
        updated["merchant"] = ["SWIGGY", "SALARY"]
        db.save_transactions(updated)
        loaded = db.load_transactions().sort_values("date")
        assert list(loaded["merchant"]) == ["SWIGGY", "SALARY"]

    def test_a_user_correction_survives_a_reimport(self, db, two_rows):
        db.save_transactions(two_rows)
        txn_id = two_rows.iloc[0]["txn_id"]
        db.record_correction(txn_id, old_category="Food & dining", new_category="Groceries")

        # The same statement is imported again; the model still says Food.
        db.save_transactions(two_rows)

        row = db.load_transactions().set_index("txn_id").loc[txn_id]
        assert row["category"] == "Groceries"
        assert row["category_source"] == SOURCE_USER
        assert row["confidence"] == pytest.approx(1.0)

    def test_an_uncorrected_row_does_take_the_new_category(self, db, two_rows):
        db.save_transactions(two_rows)
        txn_id = two_rows.iloc[0]["txn_id"]

        retrained = two_rows.copy()
        retrained.loc[0, "category"] = "Groceries"
        retrained.loc[0, "category_source"] = SOURCE_MODEL
        db.save_transactions(retrained)

        row = db.load_transactions().set_index("txn_id").loc[txn_id]
        assert row["category"] == "Groceries"

    def test_the_txn_id_is_what_makes_a_row_the_same_row(self, db, two_rows):
        db.save_transactions(two_rows)
        # One paisa different means a different transaction.
        nearly = two_rows.iloc[[0]].copy()
        nearly["amount"] = 420.01
        nearly["txn_id"] = make_txn_id(
            date=nearly.iloc[0]["date"],
            amount=420.01,
            narration=nearly.iloc[0]["narration"],
            balance=None,
            account_mask="1234",
        )
        db.save_transactions(nearly)
        assert db.count_transactions() == 3


class TestCorrections:
    def test_a_correction_is_logged(self, db, two_rows):
        db.save_transactions(two_rows)
        db.record_correction(
            two_rows.iloc[0]["txn_id"], old_category="Food & dining", new_category="Groceries"
        )
        log = db.load_corrections()
        assert len(log) == 1
        assert log.iloc[0]["old_category"] == "Food & dining"
        assert log.iloc[0]["new_category"] == "Groceries"

    def test_corrections_are_counted(self, db, two_rows):
        db.save_transactions(two_rows)
        for row in two_rows.itertuples():
            db.record_correction(row.txn_id, old_category=None, new_category="Other")
        assert db.count_corrections() == 2

    def test_clearing_transactions_clears_corrections(self, db, two_rows):
        db.save_transactions(two_rows)
        db.record_correction(two_rows.iloc[0]["txn_id"], old_category=None, new_category="Other")
        db.clear_transactions()
        # A correction whose transaction is gone would be counted forever and
        # keep asking for a retrain that cannot use it.
        assert db.count_corrections() == 0

    def test_without_a_training_timestamp_every_correction_counts(self, db, two_rows):
        db.save_transactions(two_rows)
        db.record_correction(two_rows.iloc[0]["txn_id"], old_category=None, new_category="Other")
        assert db.corrections_since_training(None) == 1

    def test_corrections_before_training_do_not_count(self, db, two_rows):
        db.save_transactions(two_rows)
        db.record_correction(two_rows.iloc[0]["txn_id"], old_category=None, new_category="Other")
        assert db.corrections_since_training("2099-01-01T00:00:00") == 0

    def test_corrections_after_training_do_count(self, db, two_rows):
        db.save_transactions(two_rows)
        db.record_correction(two_rows.iloc[0]["txn_id"], old_category=None, new_category="Other")
        assert db.corrections_since_training("2000-01-01T00:00:00") == 1


class TestRules:
    def test_round_trip(self, db):
        db.save_rule(UserRule(match_on=MatchOn.MERCHANT, pattern="BLINKIT", category="Groceries"))
        rules = db.load_rules()
        assert len(rules) == 1
        assert rules[0].category == "Groceries"
        assert rules[0].rule_id is not None

    def test_saving_the_same_target_twice_replaces_the_category(self, db):
        db.save_rule(UserRule(match_on=MatchOn.MERCHANT, pattern="BLINKIT", category="Shopping"))
        db.save_rule(UserRule(match_on=MatchOn.MERCHANT, pattern="BLINKIT", category="Groceries"))
        rules = db.load_rules()
        assert len(rules) == 1
        assert rules[0].category == "Groceries"

    def test_the_same_pattern_on_a_different_field_is_a_different_rule(self, db):
        db.save_rule(UserRule(match_on=MatchOn.MERCHANT, pattern="JIO", category="Bills & utilities"))
        db.save_rule(UserRule(match_on=MatchOn.KEYWORD, pattern="JIO", category="Shopping"))
        assert len(db.load_rules()) == 2

    def test_a_rule_can_be_deleted(self, db):
        db.save_rule(UserRule(match_on=MatchOn.MERCHANT, pattern="BLINKIT", category="Groceries"))
        db.delete_rule(db.load_rules()[0].rule_id)
        assert db.load_rules() == []

    def test_a_rule_with_an_unknown_category_is_skipped_not_fatal(self, db):
        # Simulates a category removed from categories.yaml after the rule was
        # written: the app must still start.
        with connect(db.path) as connection:
            connection.execute(
                "INSERT INTO user_rules (match_on, pattern, category) VALUES (?, ?, ?)",
                ("merchant", "GHOST", "A Category That Was Deleted"),
            )
        db.save_rule(UserRule(match_on=MatchOn.MERCHANT, pattern="BLINKIT", category="Groceries"))
        rules = db.load_rules()
        assert [r.category for r in rules] == ["Groceries"]


class TestBudgets:
    def test_round_trip(self, db):
        db.save_budgets({"Groceries": 8000.0, "Food & dining": 4000.0})
        assert db.load_budgets() == {"Groceries": 8000.0, "Food & dining": 4000.0}

    def test_saving_replaces_rather_than_merges(self, db):
        db.save_budgets({"Groceries": 8000.0, "Shopping": 3000.0})
        db.save_budgets({"Groceries": 9000.0})
        # The form posts the whole set, so a removed row means "no budget".
        assert db.load_budgets() == {"Groceries": 9000.0}

    def test_no_budgets_is_an_empty_mapping(self, db):
        assert db.load_budgets() == {}


class TestRecurring:
    @pytest.fixture
    def payment(self) -> RecurringPayment:
        return RecurringPayment(
            counterparty="NETFLIX",
            merchant="NETFLIX",
            category="Subscriptions & entertainment",
            period_days=30,
            frequency="monthly",
            typical_amount=649.0,
            latest_amount=699.0,
            amount_changed=True,
            occurrences=12,
            first_seen=pd.Timestamp("2026-01-05"),
            last_seen=pd.Timestamp("2026-12-05"),
            next_expected=pd.Timestamp("2027-01-05"),
            confidence=0.96,
            transaction_ids=["a", "b"],
        )

    def test_round_trip(self, db, payment):
        db.save_recurring([payment])
        stored = db.load_recurring()
        assert len(stored) == 1
        assert stored.iloc[0]["merchant"] == "NETFLIX"
        assert stored.iloc[0]["next_expected"] == "2027-01-05"
        assert stored.iloc[0]["latest_amount"] == pytest.approx(699.0)

    def test_saving_replaces_the_previous_detection(self, db, payment):
        db.save_recurring([payment])
        db.save_recurring([])
        # A cancelled subscription must disappear, not linger as a false alert.
        assert db.load_recurring().empty


class TestStats:
    def test_counts_and_date_span(self, db, two_rows):
        db.save_transactions(two_rows)
        db.record_correction(two_rows.iloc[0]["txn_id"], old_category=None, new_category="Other")
        db.save_rule(UserRule(match_on=MatchOn.MERCHANT, pattern="BLINKIT", category="Groceries"))

        stats = db.stats()
        assert stats["transactions"] == 2
        assert stats["corrections"] == 1
        assert stats["rules"] == 1
        assert stats["first_date"] == "2026-11-05"
        assert stats["last_date"] == "2026-11-07"

    def test_empty_database_stats(self, db):
        stats = db.stats()
        assert stats["transactions"] == 0
        assert stats["first_date"] is None

    def test_exists_is_false_before_anything_is_written(self, tmp_path):
        assert Database(path=tmp_path / "never.db").exists() is False

    def test_exists_is_true_after_a_write(self, db, two_rows):
        db.save_transactions(two_rows)
        assert db.exists() is True
