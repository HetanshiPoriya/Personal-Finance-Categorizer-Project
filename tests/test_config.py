"""Config loading and the integrity of the YAML files themselves."""

from __future__ import annotations

import pytest

from fincat import config as cfg
from fincat.config import (
    EXPENSE,
    INCOME,
    TRANSFER,
    load_categories,
    load_merchants,
    load_settings,
    project_root,
)


def test_project_root_has_configs():
    assert (project_root() / "configs").is_dir()


class TestCategories:
    def test_loads_all_categories(self):
        cats = load_categories()
        assert len(cats.categories) == 16
        assert "Food & dining" in cats.names
        assert "Other" in cats.names

    def test_names_are_unique(self):
        names = load_categories().names
        assert len(names) == len(set(names))

    def test_slugs_are_unique(self):
        slugs = [c.slug for c in load_categories().categories]
        assert len(slugs) == len(set(slugs))

    def test_kinds_are_valid(self):
        for c in load_categories().categories:
            assert c.kind in {EXPENSE, INCOME, TRANSFER}

    def test_fallback_is_a_real_category(self):
        cats = load_categories()
        assert cats.get(cats.fallback) is not None

    def test_income_and_transfers_are_separated_from_expenses(self):
        cats = load_categories()
        assert cats.income_names == ["Income"]
        # Money moved to investments or to a person is not consumption.
        assert "Investments" in cats.transfer_names
        assert "Transfers (people)" in cats.transfer_names
        assert "Investments" not in cats.expense_names

    def test_validate_falls_back_for_unknown(self):
        cats = load_categories()
        assert cats.validate("Groceries") == "Groceries"
        assert cats.validate("Nonsense") == cats.fallback

    def test_likely_recurring_are_real_categories(self):
        cats = load_categories()
        for name in cats.likely_recurring:
            assert cats.get(name) is not None, f"{name} is not a category"


class TestMerchants:
    def test_alias_index_resolves_canonical_names(self):
        m = load_merchants()
        assert m.canonical("SWIGGY") == "SWIGGY"
        assert m.canonical("BUNDL TECHNOLOGIES") == "SWIGGY"
        assert m.canonical("swigy") == "SWIGGY"  # case-insensitive
        assert m.canonical("AMZN") == "AMAZON"

    def test_unknown_alias_returns_none(self):
        assert load_merchants().canonical("NOT A REAL MERCHANT") is None

    def test_every_merchant_has_a_known_category(self):
        m = load_merchants()
        known = set(load_categories().names)
        for merchant, category in m.categories.items():
            assert category in known, f"{merchant} -> {category}"

    def test_canonical_name_is_always_its_own_alias(self):
        m = load_merchants()
        for canonical in m.categories:
            assert m.canonical(canonical) == canonical

    def test_keyword_rules_compile_and_match(self):
        m = load_merchants()
        assert m.keyword_rules
        matched = {
            rule.category
            for rule in m.keyword_rules
            if rule.regex.search("ATW-512345XXXXXX1234-S1ANMU12-MUMBAI")
        }
        assert "Cash" in matched

    def test_keyword_rule_catches_salary(self):
        m = load_merchants()
        matched = {
            rule.category
            for rule in m.keyword_rules
            if rule.regex.search("NEFT-SBIN0001234-ACME CORP-SALARY DEC 2026")
        }
        assert "Income" in matched

    def test_person_handle_hints_present(self):
        assert "@ybl" in load_merchants().person_handle_hints

    @pytest.mark.parametrize(
        ("alias", "expected_category"),
        [
            ("NETFLIX", "Subscriptions & entertainment"),
            ("ZEPTO", "Groceries"),
            ("UBER INDIA", "Transport"),
            ("IRCTC", "Travel"),
            ("ZERODHA", "Investments"),
            ("APOLLO PHARMACY", "Health"),
            ("BAJAJ FINSERV", "EMI & loans"),
        ],
    )
    def test_known_merchants_map_to_expected_category(self, alias, expected_category):
        m = load_merchants()
        canonical = m.canonical(alias)
        assert canonical is not None, alias
        assert m.category_for(canonical) == expected_category


class TestSettings:
    def test_dotted_access(self):
        s = load_settings()
        assert s.get("categorizer.confidence_threshold") == pytest.approx(0.70)
        assert s.get("recurring.min_occurrences") == 3

    def test_missing_key_returns_default(self):
        s = load_settings()
        assert s.get("nope.not.here") is None
        assert s.get("nope.not.here", 42) == 42

    def test_getitem_raises_on_missing(self):
        with pytest.raises(KeyError):
            load_settings()["nope.not.here"]

    def test_paths_resolve_against_project_root(self):
        p = load_settings().path("models_dir")
        assert p.is_absolute()
        assert p.name == "models"

    def test_sections(self):
        assert "mad_z_threshold" in load_settings().section("anomalies")

    def test_recurring_periods_cover_monthly_and_yearly(self):
        periods = load_settings().get("recurring.allowed_period_days")
        assert 30 in periods and 365 in periods


def test_reload_all_clears_caches():
    first = load_categories()
    cfg.reload_all()
    second = load_categories()
    assert first is not second
    assert first.names == second.names
