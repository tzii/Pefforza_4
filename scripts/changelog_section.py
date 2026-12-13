"""Check, and optionally extract, one version's section of CHANGELOG.md.

Release tooling, shared by CI (every pull request) and the Release workflow
(every tag) so both apply one rule: exactly one heading
``## [X.Y.Z] - YYYY-MM-DD`` whose version matches literally and whose date
is a real calendar date, followed by a non-empty section. The Release
workflow publishes the extracted section as the GitHub release notes.

Usage::

    python scripts/changelog_section.py 0.6.0                  # check only
    python scripts/changelog_section.py 0.6.0 --out notes.md   # check and extract
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from pathlib import Path

HEADING = re.compile(r"^## \[(?P<version>[^\]]+)\] - (?P<date>.*?)\s*$")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


class ChangelogError(ValueError):
    """The changelog has no usable section for the version."""


def section(text: str, version: str) -> str:
    """The body of ``version``'s section, without its heading."""
    lines = text.splitlines()
    starts = [
        i
        for i, line in enumerate(lines)
        if (match := HEADING.match(line)) and match["version"] == version
    ]
    if not starts:
        raise ChangelogError(f"no '## [{version}] - YYYY-MM-DD' section")
    if len(starts) > 1:
        raise ChangelogError(f"{len(starts)} sections for version {version}")
    start = starts[0]
    match = HEADING.match(lines[start])
    assert match is not None
    date = match["date"]
    try:
        if not DATE.fullmatch(date):
            raise ValueError(date)
        dt.date.fromisoformat(date)
    except ValueError:
        raise ChangelogError(f"section {version} has no valid YYYY-MM-DD date: {date!r}") from None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    body = "\n".join(lines[start + 1 : end]).strip()
    if not body:
        raise ChangelogError(f"section {version} is empty")
    return body + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("version", help="Version without the leading v, e.g. 0.6.0.")
    p.add_argument("--changelog", type=Path, default=Path("CHANGELOG.md"))
    p.add_argument("--out", type=Path, default=None, help="Write the section here.")
    args = p.parse_args(argv)
    try:
        body = section(args.changelog.read_text(encoding="utf-8"), args.version)
    except ChangelogError as exc:
        print(f"::error::{args.changelog}: {exc}", file=sys.stderr)
        return 1
    if args.out is not None:
        args.out.write_text(body, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
