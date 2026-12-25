"""Command line: ``python -m pefforza.scorecard [run|compare|render] ...``.

* ``python -m pefforza.scorecard`` (or ``... run``) measures everything and
  writes ``scorecard.json``;
* ``... compare BEFORE.json AFTER.json`` prints the difference as Markdown
  and exits 1 on any regression;
* ``... render README.md --scorecard benchmarks/scorecard.json`` regenerates
  the README's strength table (``--check`` only verifies it).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from pefforza.scorecard.compare import compare, failing_checks, regressions, to_markdown
from pefforza.scorecard.render import RenderError, render_file
from pefforza.scorecard.run import PROFILES, run_scorecard

logger = logging.getLogger("pefforza.scorecard")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _run(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="python -m pefforza.scorecard run")
    p.add_argument("--profile", choices=sorted(PROFILES), default="full")
    p.add_argument("--out", type=Path, default=Path("scorecard.json"))
    p.add_argument(
        "--jobs",
        type=int,
        default=os.cpu_count() or 1,
        help="Processes for the tiers that never look at the clock (default: every CPU); "
        "the results do not depend on it.",
    )
    args = p.parse_args(argv)
    if args.jobs < 1:
        p.error("--jobs must be at least 1")
    command = "python -m pefforza.scorecard" + (f" --profile {args.profile}")
    card = run_scorecard(PROFILES[args.profile], command, jobs=args.jobs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    logger.info("wrote %s (%.0f s)", args.out, card["meta"]["duration_seconds"])
    return 0


def _compare(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="python -m pefforza.scorecard compare")
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    args = p.parse_args(argv)
    if not args.before.exists():
        print(f"## Scorecard\n\nNo baseline at `{args.before}`: nothing to compare yet.")
        failing = failing_checks(_load(args.after))
        for name in failing:
            print(f"- **check fails**: `{name}`")
        return 1 if failing else 0
    base, head = _load(args.before), _load(args.after)
    rows = compare(base, head)
    print(to_markdown(base, head, rows))
    return 1 if regressions(rows) else 0


def _render(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="python -m pefforza.scorecard render")
    p.add_argument("target", type=Path, help="Markdown file with scorecard markers.")
    p.add_argument("--scorecard", type=Path, default=Path("benchmarks/scorecard.json"))
    p.add_argument("--check", action="store_true", help="Fail instead of rewriting.")
    args = p.parse_args(argv)
    try:
        in_sync = render_file(args.target, _load(args.scorecard), check=args.check)
    except RenderError as exc:
        logger.error("%s: %s", args.target, exc)
        return 2
    if not in_sync:
        logger.error(
            "%s is out of date with %s; run: python -m pefforza.scorecard render %s --scorecard %s",
            args.target,
            args.scorecard,
            args.target,
            args.scorecard,
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {"run": _run, "compare": _compare, "render": _render}
    if argv and argv[0] in commands:
        return commands[argv[0]](argv[1:])
    return _run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
