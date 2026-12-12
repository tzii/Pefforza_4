"""Generate the README's strength table from a scorecard - never typed by hand.

The README holds a block between ``<!-- scorecard:strength:begin -->`` and
``<!-- scorecard:strength:end -->``; :func:`render_file` rewrites it from
``scorecard.json`` and ``check`` mode fails when the committed text has
drifted from the committed scorecard.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pefforza.scorecard.compare import format_value

BEGIN = "<!-- scorecard:strength:begin -->"
END = "<!-- scorecard:strength:end -->"
SCORECARD_URL = "https://github.com/tzii/Pefforza_4/blob/main/benchmarks/scorecard.json"

# Tier label as it appears in the table; ``neural`` carries the README's
# hand-written footnote on training-set overlap.
_ROWS = (
    ("impossible", "`impossible`"),
    ("neural", "`neural`[^leak]"),
    ("hard", "`hard`"),
    ("medium", "`medium`"),
    ("easy", "`easy`"),
)


class RenderError(RuntimeError):
    pass


def strength_block(card: dict[str, Any]) -> str:
    metrics: dict[str, Any] = card["metrics"]
    meta: dict[str, Any] = card["meta"]
    machine = meta.get("machine", {})
    git = meta.get("git", {}) or {}

    def cell(name: str) -> str:
        return format_value(metrics.get(name)) if name in metrics else "not measured"

    lines = [
        "| Tier | Value-preserving, game lines | Value-preserving, random | "
        "Exactly optimal, game lines |",
        "|---|---:|---:|---:|",
    ]
    for tier, label in _ROWS:
        if not any(key.startswith(f"oracle.line.{tier}.") for key in metrics):
            continue
        lines.append(
            f"| {label} | {cell(f'oracle.line.{tier}.value_preserving')} | "
            f"{cell(f'oracle.random.{tier}.value_preserving')} | "
            f"{cell(f'oracle.line.{tier}.exactly_optimal')} |"
        )
    sha = (git.get("sha") or "unknown")[:10]
    lines += [
        "",
        "Brackets are 95% Wilson confidence intervals. Generated from "
        f"[`benchmarks/scorecard.json`]({SCORECARD_URL}) by `{meta.get('command')}` "
        f"at commit `{sha}` on {machine.get('cpu')} ({machine.get('os')}, "
        f"Python {machine.get('python')}"
        + (", GitHub Actions" if machine.get("ci") else "")
        + f"), {str(meta.get('started_utc', ''))[:10]}.",
    ]
    impossible = []
    for source, label in (("line", "game-line"), ("random", "random")):
        unfinished = metrics.get(f"oracle.{source}.impossible.unfinished_proofs")
        decisions = metrics.get(f"oracle.{source}.impossible.decisions", {}).get("value", {})
        if unfinished is None:
            continue
        impossible.append(
            f"{unfinished['value']} of its {sum(decisions.values())} {label} moves "
            "came from the budget fallback"
        )
    if impossible:
        misses = metrics.get("oracle.line.impossible.misses", {}).get("value", [])
        budget = meta.get("impossible_time_budget")
        lines += [
            "",
            f"On that machine, with a {budget:g} s budget per move, "
            + " and ".join(impossible)
            + " (no proof finished in time). Game-line positions where `impossible` "
            + "lost the value: "
            + (", ".join(f"`{m}`" for m in misses) if misses else "none")
            + ".",
        ]
    return "\n".join(lines)


def render_text(text: str, card: dict[str, Any]) -> str:
    begin, end = text.find(BEGIN), text.find(END)
    if begin < 0 or end < begin:
        raise RenderError(f"markers {BEGIN} ... {END} not found")
    nl = "\r\n" if "\r\n" in text else "\n"
    block = strength_block(card).replace("\n", nl)
    return text[: begin + len(BEGIN)] + nl + block + nl + text[end:]


def render_file(path: Path, card: dict[str, Any], *, check: bool = False) -> bool:
    """Rewrite the block in ``path``; with ``check``, only report drift.

    Returns True when the file is (or now is) in sync.
    """
    text = path.read_bytes().decode("utf-8")
    rendered = render_text(text, card)
    if rendered == text:
        return True
    if check:
        return False
    path.write_bytes(rendered.encode("utf-8"))
    return True


__all__ = ["BEGIN", "END", "RenderError", "render_file", "render_text", "strength_block"]
