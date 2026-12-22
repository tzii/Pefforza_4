"""Generate the README's measured tables from a scorecard - never typed by hand.

The README holds generated blocks between ``<!-- scorecard:NAME:begin -->``
and ``<!-- scorecard:NAME:end -->`` (``strength``: the tiers on the oracle;
``heldout``: every tier on the held-out set; ``ground-truth``: checks
against data from outside the project).
:func:`render_file` rewrites every block it finds from ``scorecard.json``,
and ``check`` mode fails when the committed text has drifted from the
committed scorecard.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from pefforza.scorecard.compare import format_value

# The search backend the scorecard ran on, named in the provenance line.
_BACKEND_LABEL = {"c": ", compiled search core", "python": ", pure-Python search"}


def markers(name: str) -> tuple[str, str]:
    return f"<!-- scorecard:{name}:begin -->", f"<!-- scorecard:{name}:end -->"


BEGIN, END = markers("strength")
SCORECARD_URL = "https://github.com/tzii/Pefforza_4/blob/main/benchmarks/scorecard.json"

_TIERS = ("impossible", "neural", "hard", "medium", "easy")
# The strength table never lists `neural`, even from an older scorecard that
# graded it on the oracle: its network was trained on part of the oracle.
_ORACLE_TIERS = tuple(t for t in _TIERS if t != "neural")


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
    for tier in _ORACLE_TIERS:
        if not any(key.startswith(f"oracle.line.{tier}.") for key in metrics):
            continue
        lines.append(
            f"| `{tier}` | {cell(f'oracle.line.{tier}.value_preserving')} | "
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
        + _BACKEND_LABEL.get(str(meta.get("solver_backend")), "")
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
    overlap = metrics.get("oracle.neural_training_overlap", {}).get("value")
    if overlap:
        lines += [
            "",
            f"`neural` is not in this table: {overlap.get('line', 0) + overlap.get('random', 0)} "
            f"of the {overlap.get('positions')} oracle positions ({overlap.get('line', 0)} "
            f"game-line, {overlap.get('random', 0)} random) are, up to mirroring, in the set "
            "its network was trained on. It is graded on the held-out positions below.",
        ]
    return "\n".join(lines)


def heldout_block(card: dict[str, Any]) -> str:
    metrics: dict[str, Any] = card["metrics"]
    meta: dict[str, Any] = card["meta"]
    disjoint = metrics.get("heldout.disjoint")
    if disjoint is None:
        return "Not measured by this scorecard."

    def cell(name: str) -> str:
        return format_value(metrics.get(name)) if name in metrics else "not measured"

    gen = disjoint.get("generator", {})
    first, last = disjoint.get("plies", ["?", "?"])
    commit = str(gen.get("native_solver_commit", ""))[:7]
    lines = [
        f"{disjoint.get('n', 0):,} positions between plies {first} and {last}, at most "
        f"{gen.get('per_game')} per game from {gen.get('games', 0):,} seeded games in which "
        f"each side plays the solver's best move with probability {gen.get('p_best')} and a "
        f"random legal move otherwise; scored by Pons' solver (commit `{commit}`). Disjoint "
        "from the opening book's lines, the network's training set and the oracle: "
        f"{cell('heldout.disjoint')}.",
        "",
        "| Tier | Positions | Value-preserving | Value-preserving, critical | Exactly optimal |",
        "|---|---|---:|---:|---:|",
    ]
    bounds = []
    for tier in _TIERS:
        sample = metrics.get(f"heldout.{tier}.sample", {}).get("value")
        if sample is None:
            continue
        stride, total = sample.get("stride"), sample.get("of")
        preserving = metrics.get(f"heldout.{tier}.value_preserving", {})
        positions = (
            f"all {total:,}"
            if stride == 1
            else f"every {_ordinal(stride)} (n = {preserving.get('n', 0):,})"
        )
        lines.append(
            f"| `{tier}` | {positions} | {cell(f'heldout.{tier}.value_preserving')} | "
            f"{cell(f'heldout.{tier}.value_preserving_critical')} | "
            f"{cell(f'heldout.{tier}.exactly_optimal')} |"
        )
        bound = preserving.get("failure_upper95")
        if bound is not None:
            bounds.append(
                f"`{tier}` kept the value in all {preserving.get('n'):,} positions, which "
                f"bounds its error rate below {1000 * bound:.1f} in 1,000 (one-sided 95%)."
            )
    lines += [
        "",
        "*Critical* positions are those where at least one legal move loses the value.",
    ]
    unfinished = metrics.get("heldout.impossible.unfinished_proofs")
    if unfinished is not None:
        decisions = metrics.get("heldout.impossible.decisions", {}).get("value", {})
        misses = metrics.get("heldout.impossible.misses", {}).get("value", [])
        lines += [
            "",
            f"With a {meta.get('impossible_time_budget'):g} s budget per move, "
            f"{unfinished['value']} of `impossible`'s {sum(decisions.values())} moves came from "
            "the budget fallback; its slowest move took "
            f"{cell('heldout.impossible.latency_max')} and its p99 was "
            f"{cell('heldout.impossible.latency_p99')}. " + _misses_sentence(misses),
        ]
    if bounds:
        lines += ["", *bounds]
    strided = [
        f"`{tier}`: add `--oracle-stride {stride}`"
        for tier in _TIERS
        for stride in [metrics.get(f"heldout.{tier}.sample", {}).get("value", {}).get("stride")]
        if stride not in (None, 1)
    ]
    lines += [
        "",
        "One row alone: `python -m pefforza.agent.evaluate --oracle --oracle-set heldout "
        "--difficulty <tier>`" + (f" ({'; '.join(strided)})" if strided else "") + ".",
    ]
    return "\n".join(lines)


def _misses_sentence(misses: list[str]) -> str:
    if not misses:
        return "It lost the value in no position."
    plies = sorted(len(m) for m in misses)
    where = (
        f"at ply {plies[0]}"
        if plies[0] == plies[-1]
        else f"between plies {plies[0]} and {plies[-1]}"
    )
    return (
        f"It lost the value in {len(misses)} position{'s' if len(misses) > 1 else ''}, "
        f"{'all ' if len(misses) > 1 else ''}{where} (listed in `heldout.impossible.misses`)."
    )


def ground_truth_block(card: dict[str, Any]) -> str:
    metrics: dict[str, Any] = card["metrics"]

    def cell(name: str) -> str:
        return format_value(metrics.get(name)) if name in metrics else "not measured"

    perft = metrics.get("perft.matches_oeis_a212693", {})
    tromp = metrics.get("tromp.positions_match_rules", {})
    sample = metrics.get("tromp.solver.sample", {}).get("value", {})
    solver = metrics.get("tromp.solver.wdl_match", {})
    table = [
        "| Check | Against | Result |",
        "|---|---|---:|",
        f"| Legal positions after each ply, 0 to {perft.get('max_ply', '?')} | "
        "[OEIS A212693](https://oeis.org/A212693) | "
        f"{cell('perft.matches_oeis_a212693')} |",
    ]
    notes = []
    if tromp:
        table += [
            "| Every 8-ply position with no win and no forced move, up to mirroring | "
            f"Tromp's database[^tromp], {tromp.get('rows', 0):,} positions | "
            f"{cell('tromp.positions_match_rules')} |",
            "| Opening book: win/draw/loss of the database positions it holds | "
            f"Tromp's database | {cell('tromp.book.wdl_match')} |",
            f"| Exact solver: win/draw/loss proven within {sample.get('time_budget', 0):g} s "
            f"| every {_ordinal(sample.get('stride'))} database position (n = {solver.get('n')}) | "
            f"{cell('tromp.solver.wdl_match')} |",
        ]
        notes.append(
            f"Of the {solver.get('n')} database positions given to the solver, "
            f"{cell('tromp.solver.unfinished')} did not finish within the budget and "
            f"{cell('tromp.solver.wrong')} were proven wrong."
        )
    for tier in _TIERS:
        prefix = f"tromp.moves.{tier}"
        moves = metrics.get(f"{prefix}.sample", {}).get("value")
        if moves is None:
            continue
        stride, total = moves.get("stride"), moves.get("of")
        which = f"all {total:,}" if stride == 1 else f"every {_ordinal(stride)} of {total:,}"
        table.append(
            f"| `{tier}`: moves that keep the win/draw/loss value | {which} earlier positions "
            f"Tromp's database can judge | {cell(f'{prefix}.value_preserving')} |"
        )
    if any(name.startswith("tromp.moves.") for name in metrics):
        notes.append(
            "The earlier positions are those before ply 8 where the database and the rules "
            "alone settle every move's value, at least one move loses value and neither side "
            "can win at once."
        )
    if "pons.book.exact_match" in metrics:
        table.append(
            "| Opening book: exact score of the benchmark positions it holds | "
            f"Pons' benchmark[^pons] | {cell('pons.book.exact_match')} |"
        )
    pons_rows = []
    budget = None
    for key in sorted(k for k in metrics if k.startswith("pons.") and k.endswith(".sample")):
        prefix = key.removesuffix(".sample")
        info = metrics[key]["value"]
        budget = info.get("time_budget")
        pons_rows.append(
            (
                _PONS_ORDER.get(str(info.get("set")), 99),
                f"| {info.get('set')} | every {_ordinal(info.get('stride'))} | "
                f"{cell(prefix + '.exact_match')} | {cell(prefix + '.unfinished')} | "
                f"{cell(prefix + '.wrong')} | {cell(prefix + '.mean_seconds')} |",
            )
        )
    lines = table
    if notes:
        lines += ["", *notes]
    if pons_rows:
        lines += [
            "",
            f"The exact solver on Pons' benchmark sets[^pons], exact score proven within "
            f"{budget:g} s:",
            "",
            "| Set | Positions | Exact score | Unfinished | Wrong | Mean time |",
            "|---|---|---:|---:|---:|---:|",
            *(row for _, row in sorted(pons_rows)),
        ]
    return "\n".join(lines)


_PONS_ORDER = {
    name: i
    for i, name in enumerate(
        ("End-Easy", "Middle-Easy", "Middle-Medium", "Begin-Easy", "Begin-Medium", "Begin-Hard")
    )
}


def _ordinal(n: object) -> str:
    if n == 1:
        return "position"
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(int(str(n)) % 10, "th")
    if 10 <= int(str(n)) % 100 <= 20:
        suffix = "th"
    return f"{n}{suffix}"


BLOCKS: dict[str, Callable[[dict[str, Any]], str]] = {
    "strength": strength_block,
    "heldout": heldout_block,
    "ground-truth": ground_truth_block,
}


def render_text(text: str, card: dict[str, Any]) -> str:
    """Re-render every generated block present in ``text``."""
    nl = "\r\n" if "\r\n" in text else "\n"
    found = False
    for name, build in BLOCKS.items():
        begin_marker, end_marker = markers(name)
        begin, end = text.find(begin_marker), text.find(end_marker)
        if begin < 0 and end < 0:
            continue
        if begin < 0 or end < begin:
            raise RenderError(f"unbalanced markers {begin_marker} ... {end_marker}")
        found = True
        block = build(card).replace("\n", nl)
        text = text[: begin + len(begin_marker)] + nl + block + nl + text[end:]
    if not found:
        raise RenderError("no <!-- scorecard:NAME:begin --> ... end markers found")
    return text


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


__all__ = [
    "BEGIN",
    "BLOCKS",
    "END",
    "RenderError",
    "ground_truth_block",
    "heldout_block",
    "markers",
    "render_file",
    "render_text",
    "strength_block",
]
