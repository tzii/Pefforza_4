"""Grade agents move by move on exactly-scored positions.

Every graded move keeps its position, time and - for the ``impossible``
tier - its provenance (opening book, finished proof, budget fallback or
tactical safety net), so the scorecard can count proofs that did not fit
the time budget instead of hiding them inside an accuracy figure.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from pefforza.agent.difficulty import ExactAgent
from pefforza.agent.evaluate import Agent
from pefforza.agent.minimax import tactical_safety_net
from pefforza.agent.oracle import OraclePosition
from pefforza.rules import Board, available_columns
from pefforza.scorecard.stats import percentile, percentile_ci, wilson, zero_failure_bound


def moves_text(position: OraclePosition) -> str:
    """The position as the 1-based column string the solvers use."""
    return "".join(str(c + 1) for c in position.moves)


def is_critical(position: OraclePosition) -> bool:
    """True when at least one legal move changes the game-theoretic value."""
    return any(
        not position.preserves_value(col)
        for col, score in enumerate(position.scores)
        if score is not None
    )


@dataclass(frozen=True)
class GradedMove:
    position: OraclePosition
    move: int
    preserving: bool
    optimal: bool
    critical: bool
    seconds: float
    source: str | None  # impossible only: book / proven / fallback / safety_net
    refinement_timed_out: bool = False


@dataclass(frozen=True)
class Grading:
    moves: tuple[GradedMove, ...]

    @property
    def n(self) -> int:
        return len(self.moves)

    def sources(self) -> dict[str, int]:
        return dict(Counter(m.source for m in self.moves if m.source is not None))

    def misses(self) -> list[str]:
        """Positions (column strings) where the move lost the value."""
        return [moves_text(m.position) for m in self.moves if not m.preserving]


class _Instrumented:
    """``impossible`` exactly as shipped, plus the provenance of each move."""

    def __init__(self, time_budget: float | None = None) -> None:
        self.inner = ExactAgent() if time_budget is None else ExactAgent(time_budget=time_budget)
        self.select = tactical_safety_net(self.inner)

    def __call__(self, board: Board, my_id: int, valid: list[int]) -> int:
        self.inner.last_decision = None
        return self.select(board, my_id, valid)

    @property
    def source(self) -> str:
        decision = self.inner.last_decision
        # The safety net answers immediate wins and threats without asking
        # the engine, so no decision is recorded.
        return "safety_net" if decision is None else decision.source


def instrumented_impossible(time_budget: float | None = None) -> _Instrumented:
    return _Instrumented(time_budget)


def grade(agent: Agent, positions: Iterable[OraclePosition]) -> Grading:
    """Play ``agent`` once in every position and grade each move."""
    graded = []
    for position in positions:
        board = position.board()
        valid = available_columns(board)
        start = time.perf_counter()
        move = int(agent(board, position.to_move, valid))
        seconds = time.perf_counter() - start
        source = agent.source if isinstance(agent, _Instrumented) else None
        decision = agent.inner.last_decision if isinstance(agent, _Instrumented) else None
        graded.append(
            GradedMove(
                position=position,
                move=move,
                preserving=position.preserves_value(move),
                optimal=position.is_optimal(move),
                critical=is_critical(position),
                seconds=seconds,
                source=source,
                refinement_timed_out=decision is not None and decision.refinement_timed_out,
            )
        )
    return Grading(tuple(graded))


def rate(k: int, n: int, *, deterministic: bool = True) -> dict[str, object]:
    """A rate metric: count, sample size, value and 95% Wilson interval.

    With no failure (``k == n``) it also carries ``failure_upper95``, the
    exact one-sided 95% upper bound on the failure rate, 1 - 0.05^(1/n)
    (about 3/n): what "no mistakes in n positions" actually supports.
    """
    if n == 0:
        return {"kind": "rate", "k": 0, "n": 0, "value": None, "ci95": None, "better": "higher"}
    lo, hi = wilson(k, n)
    metric: dict[str, object] = {
        "kind": "rate",
        "k": k,
        "n": n,
        "value": round(k / n, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "better": "higher",
        "deterministic": deterministic,
    }
    if k == n:
        metric["failure_upper95"] = round(zero_failure_bound(n), 6)
    return metric


def seconds_metric(
    value: float,
    *,
    ci95: tuple[float | None, float | None] | None = None,
    limit: float | None = None,
) -> dict[str, object]:
    """A timing. ``ci95`` lets compare tell a slowdown from noise; ``limit``
    is a bound the value must respect on any machine (a time budget)."""
    metric: dict[str, object] = {
        "kind": "seconds",
        "value": round(value, 4),
        "better": "lower",
        "deterministic": False,
    }
    if ci95 is not None:
        metric["ci95"] = [None if v is None else round(v, 4) for v in ci95]
    if limit is not None:
        metric["limit"] = limit
    return metric


def latency(seconds: list[float], *, budget: float | None = None) -> dict[str, dict[str, object]]:
    """Percentiles with distribution-free 95% intervals; the maximum against the budget."""
    return {
        f"latency_p{q}": seconds_metric(percentile(seconds, q), ci95=percentile_ci(seconds, q))
        for q in (50, 95, 99)
    } | {"latency_max": seconds_metric(max(seconds), limit=budget)}


__all__ = [
    "GradedMove",
    "Grading",
    "grade",
    "instrumented_impossible",
    "is_critical",
    "latency",
    "moves_text",
    "rate",
    "seconds_metric",
]
