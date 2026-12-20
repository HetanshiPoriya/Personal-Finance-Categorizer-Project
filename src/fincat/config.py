"""Configuration loading.

All tunables live in ``configs/*.yaml`` so behaviour can change without code
edits. This module finds the project root, loads the YAML files once, and
exposes small typed views over them.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR_ENV = "FINCAT_CONFIG_DIR"


def project_root() -> Path:
    """Return the repository root.

    Walks up from this file until it finds a directory containing ``configs``.
    Falls back to three levels up (src/fincat/config.py -> root).
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "configs").is_dir():
            return parent
    return here.parents[2]


def config_dir() -> Path:
    override = os.environ.get(CONFIG_DIR_ENV)
    if override:
        return Path(override).expanduser().resolve()
    return project_root() / "configs"


def _load_yaml(name: str) -> dict[str, Any]:
    path = config_dir() / name
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a mapping at the top level")
    return data


# --------------------------------------------------------------------------- #
# Categories
# --------------------------------------------------------------------------- #

EXPENSE = "EXPENSE"
INCOME = "INCOME"
TRANSFER = "TRANSFER"


@dataclass(frozen=True)
class Category:
    name: str
    slug: str
    kind: str
    icon: str = ""
    description: str = ""

    @property
    def is_expense(self) -> bool:
        return self.kind == EXPENSE

    @property
    def is_income(self) -> bool:
        return self.kind == INCOME


@dataclass(frozen=True)
class CategoryConfig:
    categories: tuple[Category, ...]
    fallback: str
    likely_recurring: frozenset[str]

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.categories]

    @property
    def expense_names(self) -> list[str]:
        return [c.name for c in self.categories if c.kind == EXPENSE]

    @property
    def income_names(self) -> list[str]:
        return [c.name for c in self.categories if c.kind == INCOME]

    @property
    def transfer_names(self) -> list[str]:
        return [c.name for c in self.categories if c.kind == TRANSFER]

    def get(self, name: str) -> Category | None:
        for c in self.categories:
            if c.name == name:
                return c
        return None

    def kind_of(self, name: str) -> str:
        cat = self.get(name)
        return cat.kind if cat else EXPENSE

    def validate(self, name: str) -> str:
        """Return ``name`` if known, else the fallback category."""
        return name if self.get(name) else self.fallback


@lru_cache(maxsize=1)
def load_categories() -> CategoryConfig:
    raw = _load_yaml("categories.yaml")
    cats: list[Category] = []
    for item in raw.get("categories", []):
        cats.append(
            Category(
                name=item["name"],
                slug=item.get("slug", item["name"].lower().replace(" ", "_")),
                kind=item.get("kind", EXPENSE).upper(),
                icon=item.get("icon", ""),
                description=item.get("description", ""),
            )
        )
    if not cats:
        raise ValueError("categories.yaml defines no categories")

    fallback = raw.get("fallback", cats[-1].name)
    known = {c.name for c in cats}
    if fallback not in known:
        raise ValueError(f"fallback category {fallback!r} is not in the category list")

    return CategoryConfig(
        categories=tuple(cats),
        fallback=fallback,
        likely_recurring=frozenset(raw.get("likely_recurring", [])),
    )


# --------------------------------------------------------------------------- #
# Merchants
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class KeywordRule:
    pattern: str
    category: str
    regex: re.Pattern[str] = field(compare=False, repr=False, default=None)  # type: ignore[assignment]


@dataclass
class MerchantConfig:
    """Merchant dictionary with pre-built lookup indexes."""

    #: canonical merchant name -> default category
    categories: dict[str, str]
    #: canonical merchant name -> list of aliases (upper-cased)
    aliases: dict[str, list[str]]
    #: alias -> canonical merchant name (exact-match index)
    alias_index: dict[str, str]
    #: narration keyword rules, checked before the merchant dictionary
    keyword_rules: tuple[KeywordRule, ...]
    #: UPI handle suffixes that usually belong to individuals
    person_handle_hints: tuple[str, ...]

    def canonical(self, alias: str) -> str | None:
        return self.alias_index.get(alias.strip().upper())

    def category_for(self, canonical_name: str) -> str | None:
        return self.categories.get(canonical_name)

    @property
    def all_aliases(self) -> list[str]:
        return list(self.alias_index.keys())


@lru_cache(maxsize=1)
def load_merchants() -> MerchantConfig:
    raw = _load_yaml("merchants.yaml")
    cat_cfg = load_categories()

    categories: dict[str, str] = {}
    aliases: dict[str, list[str]] = {}
    alias_index: dict[str, str] = {}

    for canonical, spec in (raw.get("merchants") or {}).items():
        canonical_u = canonical.strip().upper()
        category = (spec or {}).get("category")
        if category and not cat_cfg.get(category):
            raise ValueError(
                f"merchants.yaml: {canonical!r} uses unknown category {category!r}"
            )
        categories[canonical_u] = category or cat_cfg.fallback

        alias_list = [a.strip().upper() for a in (spec or {}).get("aliases", []) if a]
        if canonical_u not in alias_list:
            alias_list.insert(0, canonical_u)
        aliases[canonical_u] = alias_list
        for alias in alias_list:
            # First definition wins, so a canonical name never loses to an alias.
            alias_index.setdefault(alias, canonical_u)

    rules: list[KeywordRule] = []
    for item in raw.get("keyword_rules", []) or []:
        category = item["category"]
        if not cat_cfg.get(category):
            raise ValueError(
                f"merchants.yaml keyword_rules: unknown category {category!r}"
            )
        rules.append(
            KeywordRule(
                pattern=item["pattern"],
                category=category,
                regex=re.compile(item["pattern"], re.IGNORECASE),
            )
        )

    return MerchantConfig(
        categories=categories,
        aliases=aliases,
        alias_index=alias_index,
        keyword_rules=tuple(rules),
        person_handle_hints=tuple(
            h.lower() for h in raw.get("person_handle_hints", []) or []
        ),
    )


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


class Settings:
    """Dotted-path access over ``settings.yaml``."""

    def __init__(self, data: dict[str, Any]):
        self._data = data

    def get(self, path: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def __getitem__(self, path: str) -> Any:
        value = self.get(path, _MISSING)
        if value is _MISSING:
            raise KeyError(path)
        return value

    def section(self, name: str) -> dict[str, Any]:
        value = self.get(name, {})
        return value if isinstance(value, dict) else {}

    def path(self, name: str) -> Path:
        """Resolve a path from the ``paths`` section against the project root."""
        raw = self.get(f"paths.{name}")
        if raw is None:
            raise KeyError(f"paths.{name}")
        p = Path(raw)
        return p if p.is_absolute() else project_root() / p

    def as_dict(self) -> dict[str, Any]:
        return self._data


_MISSING = object()


@lru_cache(maxsize=1)
def load_settings() -> Settings:
    return Settings(_load_yaml("settings.yaml"))


def reload_all() -> None:
    """Clear cached configs (useful in tests and after editing YAML)."""
    load_categories.cache_clear()
    load_merchants.cache_clear()
    load_settings.cache_clear()


__all__ = [
    "EXPENSE",
    "INCOME",
    "TRANSFER",
    "Category",
    "CategoryConfig",
    "KeywordRule",
    "MerchantConfig",
    "Settings",
    "config_dir",
    "load_categories",
    "load_merchants",
    "load_settings",
    "project_root",
    "reload_all",
]
