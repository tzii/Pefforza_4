"""Difficulty tier registry shared by CLI, GUI, and physical entrypoints."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pefforza.agent.evaluate import (
    Agent,
    heuristic_agent,
    model_agent,
    random_agent,
)
from pefforza.agent.minimax import tactical_safety_net
from pefforza.agent.search import (
    BitboardSearchAgent,
    BitPosition,
    OpeningBook,
    PerfectSolver,
    default_book,
)
from pefforza.agent.search.heuristic import evaluate_threats
from pefforza.constants import DEFAULT_MODEL_PATH
from pefforza.rules import Board

logger = logging.getLogger(__name__)

# Fixed search horizon of the `hard` backend; benchmark timings depend on hardware.
HARD_BITBOARD_DEPTH = 8
# Last ply `hard` plays from the opening book: up to here the book holds every
# position, whoever played the moves before.
HARD_BOOK_PLIES = 8

# Time budget of the exact-solver `impossible` backend: the longest a move may
# take, from the moment the agent is asked to the moment it answers.
IMPOSSIBLE_TIME_BUDGET = 3.0

# The proof search stops this long before the move's budget runs out, so the
# whole move fits inside the budget, not only the search: the board
# conversion, the book lookup, the root ordering, the fallback choice, the
# compiled search noticing its deadline (it checks every 1024 nodes) and
# scheduler stalls (tens of milliseconds on shared CI runners). It is capped
# at a quarter of the budget so that small budgets still leave most of their
# time to the search (see :func:`deadline_margin`).
DEADLINE_MARGIN = 0.05
# The smallest budget handed to the solver (it rejects a budget of zero).
MIN_SEARCH_BUDGET = 1e-6

# With the pure-Python search, a *full* budget is never spent below this many
# played tokens: shallow positions almost never fit an interactive weak solve
# in pure Python, so the tier only probes cheaply and falls back fast. The
# probe is deliberately not a bypass: rare shallow positions *are* provable in
# milliseconds (the PR5 benchmark documents a 13-ply weak solve at 0.03s),
# and "proven-optimal whenever the proof fits" must stay true for them too.
# The compiled search (pefforza._csolver) proves most of them within the
# budget, so with it the full budget applies at every ply.
EXACT_SOLVE_MIN_PLIES = 14
OPENING_PROBE_BUDGET = 0.05


@dataclass(frozen=True)
class Difficulty:
    name: str
    description: str
    factory: Callable[..., Agent]


def deadline_margin(time_budget: float) -> float:
    """Seconds of a move's budget kept back from the proof search."""
    return min(DEADLINE_MARGIN, time_budget / 4)


def bitboard_agent(
    depth: int = HARD_BITBOARD_DEPTH,
    seed: int | None = None,
    book: OpeningBook | None | Literal["default"] = "default",
) -> Agent:
    """Bitboard alpha-beta agent - the ``hard`` backend.

    The opening book answers up to ply ``HARD_BOOK_PLIES``: the search cannot
    see that far ahead at any affordable depth. From then on the tier plays
    by its own judgment, a fixed-depth search that scores positions with
    :func:`pefforza.agent.search.heuristic.evaluate_threats`, so unlike
    ``impossible`` it can be beaten. Without a book it searches from the
    first move. Deterministic; ``seed`` is accepted for registry uniformity
    and ignored.
    """
    engine = BitboardSearchAgent(depth=depth, use_tt=True, evaluate=evaluate_threats)
    opening = default_book() if book == "default" else book

    def select(board: Board, my_id: int, valid: list[int]) -> int:
        if opening is not None:
            position = BitPosition.from_board(board, to_move=my_id)
            entry = opening.lookup(position) if position.moves <= HARD_BOOK_PLIES else None
            if entry is not None and entry.move in valid:
                return entry.move
        return engine.select(board, my_id, valid)

    return tactical_safety_net(select)


DecisionSource = Literal["book", "proven", "fallback"]


@dataclass(frozen=True)
class ExactDecision:
    """How :class:`ExactAgent` chose its last move.

    ``source`` is ``book`` (opening-book lookup), ``proven`` (the solver
    finished a proof: ``outcome`` says which) or ``fallback`` (the budget
    expired before the proof; ``outcome`` ``timeout_draw`` means the move is
    proven to draw at least, ``fallback`` that it only avoids an immediate
    loss).
    """

    move: int
    source: DecisionSource
    outcome: str | None
    elapsed: float
    refinement_timed_out: bool = False


class ExactAgent:
    """The ``impossible`` backend before the tactical safety net.

    Callable as an :data:`Agent`. ``last_decision`` records the provenance
    of the most recent move, so evaluation can count proofs that did not
    fit the budget instead of guessing.

    ``strong`` spends what is left of the budget after a proof on the fastest
    win or the slowest loss. By default that is on with the compiled search,
    where it takes milliseconds, and off with the pure-Python one, where it
    would use up the whole budget on moves that are already decided.
    """

    def __init__(
        self,
        time_budget: float = IMPOSSIBLE_TIME_BUDGET,
        book: OpeningBook | None | Literal["default"] = "default",
        *,
        strong: bool | None = None,
    ) -> None:
        self.time_budget = time_budget
        self.solver = PerfectSolver(table_size_bits=21)
        self.book = default_book() if book == "default" else book
        self.strong = self.solver.backend == "c" if strong is None else strong
        self.last_decision: ExactDecision | None = None

    def __call__(self, board: Board, my_id: int, valid: list[int]) -> int:
        start = time.perf_counter()
        # One deadline for the whole move: the search gets what is left of
        # the budget minus the margin, never the full budget afresh.
        deadline = start + self.time_budget - deadline_margin(self.time_budget)
        position = BitPosition.from_board(board, to_move=my_id)
        if self.book is not None:
            entry = self.book.lookup(position)
            if entry is not None and entry.move in valid:
                return self._decide(entry.move, "book", None, start)
        budget = (
            self.time_budget
            if self.solver.backend == "c" or position.moves >= EXACT_SOLVE_MIN_PLIES
            else OPENING_PROBE_BUDGET
        )
        # Past the deadline already (only with a budget of microseconds), the
        # solver still gets a token budget: it answers at once with its
        # tactically-safe fallback, or a proof that needs no search.
        budget = max(min(budget, deadline - time.perf_counter()), MIN_SEARCH_BUDGET)
        result = (
            self.solver.solve_root(position, time_budget=budget, strong=True)
            if self.strong
            else self.solver.solve_root(position, time_budget=budget)
        )
        move = result.move if result.move in valid else valid[0]
        source: DecisionSource = "proven" if result.proven and move == result.move else "fallback"
        decided = self._decide(move, source, result.outcome, start, result.refinement_timed_out)
        if source == "fallback":
            # Every unfinished proof is visible in the log, not only in the scorecard.
            logger.info(
                "impossible: no proof within %.2f s at ply %d; playing %s, column %d",
                budget,
                position.moves,
                "a move proven to draw at least"
                if result.outcome == "timeout_draw" and move == result.move
                else "the tactically-safe fallback",
                move + 1,
            )
        return decided

    def _decide(
        self,
        move: int,
        source: DecisionSource,
        outcome: str | None,
        start: float,
        refinement_timed_out: bool = False,
    ) -> int:
        self.last_decision = ExactDecision(
            move, source, outcome, time.perf_counter() - start, refinement_timed_out
        )
        return move


def exact_agent(
    time_budget: float = IMPOSSIBLE_TIME_BUDGET,
    seed: int | None = None,
    book: OpeningBook | None | Literal["default"] = "default",
    *,
    strong: bool | None = None,
) -> Agent:
    """Exact agent - the ``impossible`` backend.

    Opening: the bundled exact opening book (``scripts/build_opening_book.py``)
    answers every position the AI can reach up to its ``max_ply`` with a
    strongly optimal move - fastest win, slowest loss, else a draw.

    Beyond the book the exact solver weak-solves the position under a real
    time budget, which bounds the whole move: the search stops
    :func:`deadline_margin` seconds early (``DEADLINE_MARGIN``, 50 ms at the
    default budget) so the answer arrives within the budget, not after it.
    The move is proven value-preserving (a won game stays won,
    a drawn one drawn) whenever the solver completes, and with the compiled
    search it is also the fastest win or slowest loss when that proof fits
    too (``strong``, see :class:`ExactAgent`); how many proofs fit
    depends on the CPU and on whether the compiled search core is built
    (``python -m pefforza.agent.evaluate --oracle --difficulty impossible``;
    the README tables give the CI runner's figures).
    When a proof does not fit - e.g. an off-book shallow position set up on
    a physical board - the move is a deterministic tactically-safe fallback
    that avoids an immediate loss whenever possible, a one-ply guarantee
    rather than a game-theoretic one.
    On the pure-Python search, shallow off-book positions (below
    ``EXACT_SOLVE_MIN_PLIES``) are only probed with a small budget; the
    compiled core gives them the full budget. The solver and its transposition table
    persist across the whole game, so later moves reuse earlier proofs.
    Deterministic; ``seed`` is accepted for registry uniformity and ignored.
    """
    return tactical_safety_net(ExactAgent(time_budget=time_budget, book=book, strong=strong))


# The neural tier needs the model path at build time, so it's handled
# separately in :func:`build_opponent`.
DIFFICULTIES: dict[str, Difficulty] = {
    "easy": Difficulty(
        "easy",
        "Random opponent. Picks any legal column.",
        random_agent,
    ),
    "medium": Difficulty(
        "medium",
        "1-ply heuristic: win-if-you-can, block-if-you-must, prefer center.",
        heuristic_agent,
    ),
    "hard": Difficulty(
        "hard",
        (
            f"Opening book for the first {HARD_BOOK_PLIES} moves, then a depth-"
            f"{HARD_BITBOARD_DEPTH} search that knows which threats will count."
        ),
        bitboard_agent,
    ),
    "impossible": Difficulty(
        "impossible",
        (
            "Exact opening book, then the exact solver: a proven move when the "
            f"proof fits the ~{IMPOSSIBLE_TIME_BUDGET:.0f}s budget, otherwise a "
            "tactically-safe fallback."
        ),
        exact_agent,
    ),
}

DIFFICULTY_NAMES: tuple[str, ...] = (*DIFFICULTIES.keys(), "neural")
DEFAULT_DIFFICULTY = "hard"


class ModelUnavailableError(RuntimeError):
    """The ``neural`` checkpoint could not be loaded and no fallback is allowed."""


def build_opponent(
    name: str,
    seed: int | None = None,
    model_path: Path | None = None,
    *,
    strict: bool = False,
    on_fallback: Callable[[str], None] | None = None,
) -> Agent:
    """Return an agent callable for the requested difficulty.

    Falls back to the heuristic agent if ``neural`` is requested but the model
    cannot be loaded — the game stays playable instead of crashing.
    ``on_fallback``, when supplied, then receives the name of the tier that
    plays instead, so an interface can show it. With ``strict`` (evaluation
    and the scorecard) it raises :class:`ModelUnavailableError` instead: a
    measurement labelled ``neural`` must never grade the heuristic.
    """
    name = name.lower()
    if name in DIFFICULTIES:
        return DIFFICULTIES[name].factory(seed=seed)

    if name == "neural":
        path = Path(model_path or DEFAULT_MODEL_PATH)

        def unavailable(reason: str) -> Agent:
            if strict:
                raise ModelUnavailableError(reason)
            logger.warning("%s; using heuristic.", reason)
            if on_fallback is not None:
                on_fallback("medium")
            return heuristic_agent(seed=seed)

        if not path.is_file():
            return unavailable(f"Model not found at {path}")

        if path.suffix.lower() == ".onnx":
            from pefforza.agent.onnx_export import onnx_agent

            try:
                policy = onnx_agent(path)
            except Exception as exc:
                return unavailable(f"Failed to load ONNX model {path} ({exc})")
            if strict:
                return policy

            def casual_policy(board: Board, my_id: int, valid: list[int]) -> int:
                nonlocal policy
                try:
                    return policy(board, my_id, valid)
                except ModelUnavailableError as exc:
                    policy = unavailable(str(exc))
                    return policy(board, my_id, valid)

            return casual_policy

        try:
            from stable_baselines3 import PPO  # local import; optional dep
        except Exception as exc:  # pragma: no cover - optional dep
            return unavailable(f"stable-baselines3 unavailable ({exc})")
        try:
            model = PPO.load(str(path))
        except Exception as exc:
            return unavailable(f"Failed to load {path} ({exc})")
        return model_agent(model)

    raise ValueError(f"Unknown difficulty: {name!r}. Choose from {DIFFICULTY_NAMES}")


def describe_difficulties() -> str:
    rows = [f"  {d.name:<11} {d.description}" for d in DIFFICULTIES.values()]
    rows.append(
        "  neural      CNN distilled from exact solver labels (bundled checkpoint); "
        "plays from the network alone, no search."
    )
    return "\n".join(rows)


__all__ = [
    "DEADLINE_MARGIN",
    "DEFAULT_DIFFICULTY",
    "DIFFICULTIES",
    "DIFFICULTY_NAMES",
    "Difficulty",
    "EXACT_SOLVE_MIN_PLIES",
    "ExactAgent",
    "ExactDecision",
    "HARD_BITBOARD_DEPTH",
    "HARD_BOOK_PLIES",
    "IMPOSSIBLE_TIME_BUDGET",
    "MIN_SEARCH_BUDGET",
    "ModelUnavailableError",
    "OPENING_PROBE_BUDGET",
    "bitboard_agent",
    "build_opponent",
    "deadline_margin",
    "describe_difficulties",
    "exact_agent",
]
