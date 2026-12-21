"""Guards against the project promising something it does not deliver.

Every gap this file checks for was a real one, found by audit rather than by a
failing test, because nothing in the suite had ever compared what the project
*advertises* against what it *implements*:

- the Upload page offered ``.xls``/``.xlsx`` with no Excel reader installed
- ``pyproject.toml`` declared a ``fincat`` console script whose module did not
  exist, so ``pip install`` produced a command that crashed
- the ``forecast`` extra installed Prophet, which nothing imports
- ``forecast.models`` listed a ``lightgbm`` method that does not exist and
  silently left out three methods that do
- three ``privacy.*`` settings were never read by anything

The common shape is a promise in configuration, packaging or the UI that no
code honours. Unit tests do not catch it, because each half works fine on its
own. These tests compare the two halves.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
import yaml

try:  # tomllib is stdlib from 3.11; the CI matrix still covers 3.10
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - only on Python 3.10
    import tomli as tomllib

from fincat.analytics.forecast import BASELINE, METHODS
from fincat.config import load_settings
from fincat.parsing.csv_parser import CsvStatementParser

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_DIRS = ("src", "app", "scripts")


def _pyproject() -> dict:
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)


def _code_text() -> str:
    """Every line of first-party Python, concatenated."""
    chunks = []
    for directory in CODE_DIRS:
        for path in (PROJECT_ROOT / directory).rglob("*.py"):
            if "egg-info" in str(path):
                continue
            chunks.append(path.read_text(encoding="utf-8"))
    return "\n".join(chunks)


class TestForecastMethods:
    """``forecast.models`` is a list of names resolved against ``METHODS``.

    A name that is not in ``METHODS`` is silently dropped, and a method missing
    from the list silently never competes. Both failures are invisible at
    runtime, and both were present.
    """

    def test_every_configured_method_exists(self):
        configured = list(load_settings().get("forecast.models", []))

        unknown = [name for name in configured if name not in METHODS]

        assert not unknown, (
            f"configs/settings.yaml lists forecast method(s) {unknown} that "
            f"fincat.analytics.forecast.METHODS does not implement; they are "
            f"filtered out silently. Implemented: {sorted(METHODS)}"
        )

    def test_every_implemented_method_is_configured(self):
        configured = set(load_settings().get("forecast.models", []))

        missing = sorted(set(METHODS) - configured)

        assert not missing, (
            f"fincat.analytics.forecast implements {missing} but "
            f"configs/settings.yaml does not list them, so they never compete "
            f"in the backtest. Either list them or delete the implementation."
        )

    def test_the_baseline_is_configured(self):
        """If the baseline is dropped, there is nothing to beat."""
        assert BASELINE in set(load_settings().get("forecast.models", []))


class TestPackaging:
    def test_every_console_script_is_importable(self):
        """``pip install`` creates these commands; a bad one crashes on run."""
        scripts = _pyproject().get("project", {}).get("scripts", {})

        for name, target in scripts.items():
            module_path = target.split(":", 1)[0]
            relative = Path("src") / Path(*module_path.split("."))
            exists = (PROJECT_ROOT / relative).with_suffix(".py").exists() or (
                PROJECT_ROOT / relative / "__init__.py"
            ).exists()
            assert exists, (
                f"pyproject.toml declares console script {name!r} -> {target!r}, "
                f"but module {module_path!r} does not exist. Installing the "
                f"package would create a {name!r} command that fails with "
                f"ModuleNotFoundError."
            )

    def test_every_optional_extra_is_actually_used(self):
        """An extra nobody imports installs weight and changes nothing."""
        extras = _pyproject().get("project", {}).get("optional-dependencies", {})
        # The tests count as a use: a dev extra exists to support them. This
        # check caught its own narrowness when ``tomli`` was added for the
        # Python 3.10 leg and only ``tests/`` imports it.
        code = _code_text() + "\n".join(
            path.read_text(encoding="utf-8")
            for path in (PROJECT_ROOT / "tests").rglob("*.py")
        )
        # Tooling is invoked as a command, not imported.
        tooling = {"pytest", "pytest-cov", "ruff", "streamlit", "plotly"}

        unused: list[str] = []
        for extra, requirements in extras.items():
            for requirement in requirements:
                package = re.split(r"[<>=!\[;\s]", requirement, maxsplit=1)[0]
                if package in tooling:
                    continue
                module = package.replace("-", "_")
                if not re.search(rf"\b(?:import|from)\s+{re.escape(module)}\b", code):
                    unused.append(f"{extra}:{package}")

        assert not unused, (
            f"pyproject.toml declares optional dependenc(ies) {unused} that no "
            f"first-party module imports. Installing the extra has no effect."
        )

    def test_declared_dependencies_cover_what_is_imported(self):
        """Every directly imported package must be installable from the metadata.

        This would *not* have caught the openpyxl gap: pandas loads it as a
        backend, so it appears in no import statement. Only exercising the
        format catches that one, which is why ``tests/test_csv_parser.py``
        round-trips a real spreadsheet. This test covers the simpler case of an
        import nobody declared.
        """
        project = _pyproject()["project"]
        declared = {
            re.split(r"[<>=!\[;\s]", requirement, maxsplit=1)[0].lower()
            for requirement in project.get("dependencies", [])
        }
        for requirements in project.get("optional-dependencies", {}).values():
            declared |= {
                re.split(r"[<>=!\[;\s]", r, maxsplit=1)[0].lower() for r in requirements
            }

        # Import name -> distribution name, where they differ.
        aliases = {
            "sklearn": "scikit-learn",
            "yaml": "pyyaml",
            "dateutil": "python-dateutil",
            "fitz": "pymupdf",
        }
        stdlib_and_local = {
            "fincat", "state", "__future__", "abc", "argparse", "calendar",
            "collections", "contextlib", "csv", "dataclasses", "datetime",
            "enum", "functools", "hashlib", "io", "json", "math", "os",
            "pathlib", "random", "re", "shutil", "sqlite3", "statistics",
            "subprocess", "sys", "tempfile", "textwrap", "time", "tomllib",
            "typing", "unicodedata", "warnings", "zipfile",
        }

        imported: set[str] = set()
        for directory in CODE_DIRS:
            for path in (PROJECT_ROOT / directory).rglob("*.py"):
                if "egg-info" in str(path):
                    continue
                try:
                    tree = ast.parse(path.read_text(encoding="utf-8"))
                except SyntaxError:  # pragma: no cover - would fail elsewhere
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        imported |= {a.name.split(".")[0] for a in node.names}
                    elif (
                        isinstance(node, ast.ImportFrom)
                        and node.level == 0
                        and node.module
                    ):
                        imported.add(node.module.split(".")[0])

        undeclared = sorted(
            name
            for name in imported - stdlib_and_local
            if aliases.get(name, name).lower() not in declared
        )

        assert not undeclared, (
            f"{undeclared} are imported by first-party code but declared in "
            f"neither dependencies nor any optional extra of pyproject.toml. "
            f"They will be missing from a fresh install."
        )

    def test_requirements_txt_matches_the_runtime_dependencies(self):
        """Deployment installs from requirements.txt, not from pyproject."""
        project = _pyproject()["project"]
        core = {
            re.split(r"[<>=!\[;\s]", r, maxsplit=1)[0].lower()
            for r in project["dependencies"]
        }
        text = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
        pinned = {
            re.split(r"[<>=!\[;\s]", line, maxsplit=1)[0].lower()
            for line in text.splitlines()
            if line.strip() and not line.startswith("#")
        }

        missing = sorted(core - pinned)
        assert not missing, (
            f"{missing} are required by pyproject.toml but absent from "
            f"requirements.txt, so a deployment would not install them."
        )


class TestUploadPageClaims:
    """The Upload page's file picker is a promise about what can be parsed."""

    @staticmethod
    def _offered_types() -> list[str]:
        source = (PROJECT_ROOT / "app" / "pages" / "1_Upload.py").read_text(
            encoding="utf-8"
        )
        match = re.search(r"type=\[([^\]]*)\]", source)
        assert match, "could not find the file_uploader type= list"
        return re.findall(r'"([^"]+)"', match.group(1))

    def test_every_offered_type_can_be_parsed(self):
        offered = self._offered_types()
        parseable = {s.lstrip(".") for s in CsvStatementParser.SUFFIXES} | {"pdf"}

        unsupported = sorted(set(offered) - parseable)

        assert not unsupported, (
            f"The Upload page offers {unsupported}, which no parser accepts. "
            f"Uploading one would fail. Parseable: {sorted(parseable)}"
        )

    def test_xls_is_not_offered(self):
        """Reading OLE2 needs xlrd, which is deliberately not a dependency."""
        assert "xls" not in self._offered_types()

    @pytest.mark.parametrize("required", ["pdf", "csv", "xlsx"])
    def test_the_main_formats_stay_offered(self, required):
        assert required in self._offered_types()


class TestSettingsAreRead:
    """A setting nothing reads is a lie about what is configurable."""

    #: Keys reached indirectly, so a literal search will not find them.
    #: ``paths.*`` go through ``Settings.path(name)``; ``categorizer.tfidf.*``
    #: through ``settings.section("categorizer")["tfidf"]``.
    INDIRECT = ("paths.", "categorizer.tfidf.")
    #: Not a setting, just stamped into the file.
    METADATA = ("version",)

    def test_no_setting_is_dead(self):
        config = yaml.safe_load(
            (PROJECT_ROOT / "configs" / "settings.yaml").read_text(encoding="utf-8")
        )

        leaves: list[str] = []

        def walk(node, prefix=""):
            if isinstance(node, dict):
                for key, value in node.items():
                    path = f"{prefix}{key}"
                    if isinstance(value, dict):
                        walk(value, path + ".")
                    else:
                        leaves.append(path)
            else:  # pragma: no cover - top level is always a mapping
                leaves.append(prefix.rstrip("."))

        walk(config)
        code = _code_text()

        dead = [
            key
            for key in leaves
            if key not in self.METADATA
            and not key.startswith(self.INDIRECT)
            and key.split(".")[-1] not in code
        ]

        assert not dead, (
            f"configs/settings.yaml declares {dead}, which no code reads. "
            f"Changing them has no effect. Either wire them up or remove them."
        )
