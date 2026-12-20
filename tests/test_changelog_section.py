"""The CHANGELOG rule shared by CI and the Release workflow (scripts/changelog_section.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "changelog_section", ROOT / "scripts" / "changelog_section.py"
)
assert _spec is not None and _spec.loader is not None
changelog_section = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(changelog_section)
ChangelogError = changelog_section.ChangelogError
section = changelog_section.section

GOOD = """# Changelog

## [Unreleased]

- pending

## [0.6.0] - 2026-12-12

First release.

- a change

## [0.5.0] - 2026-11-01

- older
"""


def test_extracts_exactly_one_section():
    assert section(GOOD, "0.6.0") == "First release.\n\n- a change\n"
    assert section(GOOD, "0.5.0") == "- older\n"


@pytest.mark.parametrize(
    ("heading", "error"),
    [
        # Review finding: the version was an unescaped regex and one digit
        # passed as a date, so this heading satisfied the old grep.
        ("## [0x6x0] - 2", "no '## \\[0.6.0\\]"),
        ("## [0.6.0] - 2", "valid YYYY-MM-DD"),
        ("## [0.6.0] - 2026-13-40", "valid YYYY-MM-DD"),
        ("## [0.6.0] - 20261212", "valid YYYY-MM-DD"),
        ("## [0.6.0]", "no '## \\[0.6.0\\]"),
        ("## [0.6.00] - 2026-12-12", "no '## \\[0.6.0\\]"),
    ],
)
def test_rejects_malformed_headings(heading: str, error: str):
    text = GOOD.replace("## [0.6.0] - 2026-12-12", heading)
    with pytest.raises(ChangelogError, match=error):
        section(text, "0.6.0")


def test_rejects_an_empty_or_duplicated_section():
    empty = GOOD.replace("First release.\n\n- a change\n", "")
    with pytest.raises(ChangelogError, match="empty"):
        section(empty, "0.6.0")
    twice = GOOD + "\n## [0.6.0] - 2026-12-13\n\n- again\n"
    with pytest.raises(ChangelogError, match="2 sections"):
        section(twice, "0.6.0")


def test_cli_checks_and_writes_the_notes(tmp_path: Path, capsys):
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(GOOD, encoding="utf-8")
    notes = tmp_path / "notes.md"
    args = ["--changelog", str(changelog)]
    assert changelog_section.main(["0.6.0", *args, "--out", str(notes)]) == 0
    assert notes.read_text(encoding="utf-8") == "First release.\n\n- a change\n"
    assert changelog_section.main(["9.9.9", *args]) == 1
    assert "::error::" in capsys.readouterr().err


def test_the_project_version_has_a_section():
    """What CI checks on every pull request (tomllib needs Python 3.11)."""
    import re

    pyproject = (ROOT / "pyproject.toml").read_text("utf-8")
    match = re.search(r'^version = "([^"]+)"', pyproject, re.MULTILINE)
    assert match is not None
    assert section((ROOT / "CHANGELOG.md").read_text("utf-8"), match[1])
