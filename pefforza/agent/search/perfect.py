"""Exact Connect Four solver backing the public ``impossible`` tier.

Phase 2 of the solver roadmap: threat pruning and move generation use the
pure bit-mask formulas (immediate-win detection, forced replies, double-
threat losses, and exclusion of moves that open an opponent win), the
transposition table is symmetry-canonical and fixed-size, and move ordering
prefers the transposition move and the moves creating the most winning
spots. :meth:`PerfectSolver.solve_root` turns the solver into an anytime
player - proven-optimal moves whenever a proof fits the time budget (root
moves are proven in interleaved rounds so a cheap winning proof is never
starved by expensive refutations), with a deterministic tactically-safe
fallback (never gifts an immediate win) when it does not. The opening is
covered by the exact opening book in :mod:`pefforza.agent.search.book`; see
docs/search_engine.md.

The negamax search and its transposition table run in C when the optional
extension ``pefforza._csolver`` is built (release wheels include it): the
same algorithm, node for node, much faster (``scripts/check_csolver.py``
prints both backends' times). The pure-Python search below is the reference
and the fallback; set ``PEFFORZA_PURE_PYTHON=1`` to force it.
"""

from __future__ import annotations

import importlib
import logging
import os
import time
from array import array
from dataclasses import dataclass
from enum import Enum, auto
from types import ModuleType
from typing import Any, Literal

from pefforza.constants import COLS

from .bitboard import (
    COLUMN_MASKS,
    MOVE_ORDER,
    TOTAL_CELLS,
    BitPosition,
    compute_winning_positions,
    has_alignment,
)

logger = logging.getLogger(__name__)


def _load_csolver() -> ModuleType | None:
    """The compiled search core, or None: then the pure-Python search is used."""
    try:
        return importlib.import_module("pefforza._csolver")
    except ImportError as exc:
        not_built = isinstance(exc, ModuleNotFoundError) and exc.name == "pefforza._csolver"
        if not not_built:  # built but not loadable: wrong ABI, missing DLL, ...
            logger.warning(
                "pefforza._csolver cannot be loaded (%s); using the pure-Python search", exc
            )
        return None


_csolver = _load_csolver()

Backend = Literal["auto", "c", "python"]
PURE_PYTHON_ENV = "PEFFORZA_PURE_PYTHON"
# Search statuses returned by _csolver.Solver.negamax (pinned by the tests).
_STATUS_NODE_LIMIT = 1
_STATUS_TIMEOUT = 2
_MOVE_RANK = {col: rank for rank, col in enumerate(MOVE_ORDER)}


def c_solver_available() -> bool:
    """Whether the compiled search core ``pefforza._csolver`` is importable."""
    return _csolver is not None


def resolve_backend(backend: Backend = "auto") -> Literal["c", "python"]:
    """The search core a solver uses: ``auto`` is C when available, unless
    ``PEFFORZA_PURE_PYTHON`` is set to a non-empty value other than ``0``."""
    if backend == "python":
        return "python"
    if backend == "c":
        if _csolver is None:
            raise RuntimeError("the C solver extension pefforza._csolver is not built")
        return "c"
    if backend != "auto":
        raise ValueError(f"unknown solver backend {backend!r}")
    forced = os.environ.get(PURE_PYTHON_ENV, "") not in ("", "0")
    return "python" if forced or _csolver is None else "c"


class PerfectSearchTimeoutError(RuntimeError):
    pass


class _NodeLimitReachedError(Exception):
    """Internal: a root move used up its allowance for this round."""


# Initial per-move node allowance of the interleaved root search; it grows
# 4x per round. Small enough that easy proofs surface first, large enough
# that the bounded re-search overhead stays negligible.
ROOT_NODE_ALLOWANCE = 2_000


class ExactBound(Enum):
    EXACT = auto()
    LOWER = auto()
    UPPER = auto()


_BOUND_TO_CODE = {ExactBound.EXACT: 0, ExactBound.LOWER: 1, ExactBound.UPPER: 2}
_BOUND_FROM_CODE = (ExactBound.EXACT, ExactBound.LOWER, ExactBound.UPPER)
_NO_MOVE_CODE = 0b111
# 2^64 / golden ratio, odd; the same constant as in _csolver.c.
_HASH_MULTIPLIER = 0x9E3779B97F4A7C15
_U64_MASK = (1 << 64) - 1


class _TranspositionTable:
    """Fixed-size, replace-always transposition table over parallel int arrays.

    A plain dict grows without bound and pays hashing/object overhead; this
    table hashes each key to a slot of two ``array('q')`` buffers and stores
    each entry packed into one int: 6 bits of score, 2 bits of bound, 3 bits
    of best move. Collisions replace the previous entry - standard for
    game solvers, deterministic for a given size, and no correctness impact
    because stored values are always sound alpha-beta bounds.
    """

    __slots__ = ("_keys", "_entries", "_shift")

    def __init__(self, size_bits: int) -> None:
        if not 4 <= size_bits <= 30:
            raise ValueError("size_bits must be in [4, 30]")
        size = 1 << size_bits
        self._shift = 64 - size_bits
        # -1 in every key slot marks "empty"; entries start packed as zeroes.
        self._keys = array("q", b"\xff" * (8 * size))
        self._entries = array("q", bytes(8 * size))

    def _index(self, key: int) -> int:
        """Fibonacci hashing: the top bits of ``key * 2^64/phi`` modulo 2^64.

        The low bits of a key hold only the leftmost columns, so using them
        directly maps every position that differs elsewhere to the same slot.
        """
        return ((key * _HASH_MULTIPLIER) & _U64_MASK) >> self._shift

    def get(self, key: int) -> tuple[int, ExactBound, int | None] | None:
        index = self._index(key)
        if self._keys[index] != key:
            return None
        packed = self._entries[index]
        move = packed & 0b111
        return (
            ((packed >> 5) & 0b111111) - 32,
            _BOUND_FROM_CODE[(packed >> 3) & 0b11],
            None if move == _NO_MOVE_CODE else move,
        )

    def put(self, key: int, value: int, bound: ExactBound, best_move: int | None) -> None:
        index = self._index(key)
        self._keys[index] = key
        move = _NO_MOVE_CODE if best_move is None else best_move
        self._entries[index] = ((value + 32) << 5) | (_BOUND_TO_CODE[bound] << 3) | move

    def clear(self) -> None:
        self._keys = array("q", b"\xff" * len(self._keys) * 8)
        self._entries = array("q", bytes(len(self._entries) * 8))


@dataclass(frozen=True, slots=True)
class PerfectResult:
    score: int
    nodes: int
    elapsed: float


Outcome = Literal["win_now", "proven_win", "proven_draw", "all_lost", "timeout_draw", "fallback"]


@dataclass(frozen=True, slots=True)
class RootResult:
    """Result of :meth:`PerfectSolver.solve_root` (anytime interactive play).

    ``outcome`` explains the provenance: ``win_now`` / ``proven_win`` /
    ``proven_draw`` / ``all_lost`` carry a proof that the move keeps the
    game value (``proven=True``). The budget expired on the other two:
    ``timeout_draw`` plays a move proven to draw at least while another
    root move was still unresolved and might win, and ``fallback`` a move
    only guaranteed not to gift an immediate win. Neither is proven.
    """

    move: int
    outcome: Outcome
    proven: bool
    nodes: int
    elapsed: float
    # A clock-limited choice among proven moves affects distance, not game value.
    refinement_timed_out: bool = False


def opening_fallback_move(position: BitPosition) -> int:
    """Deterministic tactically-safe move for positions without proof time.

    Takes an immediate win if one exists, else a move that does not gift the
    opponent an immediate win (one-ply safety), preferring the ones creating
    the most winning spots (center-first on ties). This is *not* a
    game-theoretic guarantee: it only avoids an immediate loss whenever an
    avoiding move exists. Returns -1 for finished games.
    """
    if position.previous_player_won or has_alignment(position.current) or position.is_full:
        return -1
    wins = position.winning_moves_mask()
    if wins:
        return next(col for col in MOVE_ORDER if wins & COLUMN_MASKS[col])

    safe = position.non_losing_moves_mask()
    candidates = [col for col in MOVE_ORDER if safe & COLUMN_MASKS[col]]
    if not candidates:
        legal = [col for col in MOVE_ORDER if position.can_play(col)]
        return legal[0] if legal else -1

    def spots(col: int) -> int:
        bit = position.move_bit(col)
        return compute_winning_positions(position.current | bit, position.mask | bit).bit_count()

    candidates.sort(key=spots, reverse=True)  # stable: ties keep center-first order
    return candidates[0]


class PerfectSolver:
    """Exact win/draw/loss solver for legal non-terminal positions.

    ``backend`` picks the search core: ``c`` (the compiled extension),
    ``python`` (the reference implementation) or ``auto`` (see
    :func:`resolve_backend`). Both visit the same nodes and return the same
    values; only the speed differs.
    """

    def __init__(self, table_size_bits: int = 20, *, backend: Backend = "auto") -> None:
        if not 4 <= table_size_bits <= 30:
            raise ValueError("size_bits must be in [4, 30]")
        self.backend = resolve_backend(backend)
        self._core: Any = None  # _csolver.Solver when the backend is C
        self._table: _TranspositionTable | None = None
        if self.backend == "c":
            assert _csolver is not None
            self._core = _csolver.Solver(table_size_bits)
        else:
            self._table = _TranspositionTable(table_size_bits)
        self._nodes = 0
        self._deadline: float | None = None
        self._node_limit: int | None = None

    def clear_cache(self) -> None:
        if self._core is not None:
            self._core.clear()
        else:
            assert self._table is not None
            self._table.clear()

    def _table_get(self, key: int) -> tuple[int, ExactBound, int | None] | None:
        if self._core is None:
            assert self._table is not None
            return self._table.get(key)
        entry = self._core.get(key)
        if entry is None:
            return None
        value, bound, move = entry
        return value, _BOUND_FROM_CODE[bound], None if move == _NO_MOVE_CODE else move

    def _search(self, position: BitPosition, alpha: int, beta: int) -> int:
        """One negamax search under the current node limit and deadline."""
        if self._core is None:
            return self._negamax(position, alpha, beta)
        limit = 0
        if self._node_limit is not None:
            limit = self._node_limit - self._nodes
            if limit <= 0:  # the Python search would stop at its first node
                self._nodes += 1
                raise _NodeLimitReachedError
        time_limit = -1.0
        if self._deadline is not None:
            time_limit = max(0.0, self._deadline - time.perf_counter())
        status, value, nodes = self._core.negamax(
            position.current, position.mask, position.moves, alpha, beta, limit, time_limit
        )
        self._nodes += nodes
        if status == _STATUS_NODE_LIMIT:
            raise _NodeLimitReachedError
        if status == _STATUS_TIMEOUT:
            raise PerfectSearchTimeoutError("exact search deadline expired")
        return int(value)

    def solve(
        self,
        position: BitPosition,
        *,
        weak: bool = False,
        time_budget: float | None = None,
    ) -> PerfectResult:
        """Return the exact game-theoretic score.

        Positive means the player to move can force a win, zero a draw, and
        negative a forced loss. Magnitude encodes distance to the game end,
        following the conventional Connect Four solver score.

        ``weak=True`` computes only win/draw/loss (-1/0/+1), which is often
        sufficient for an "impossible" opponent and permits tighter windows.
        """
        if position.previous_player_won or has_alignment(position.current):
            raise ValueError("position is already terminal: a player won")
        if time_budget is not None and time_budget <= 0:
            raise ValueError("time_budget must be > 0")

        self._nodes = 0
        self._deadline = None if time_budget is None else time.perf_counter() + time_budget
        start = time.perf_counter()
        try:
            score = self._solve_score(position, weak=weak)
        finally:
            self._deadline = None

        return PerfectResult(score=score, nodes=self._nodes, elapsed=time.perf_counter() - start)

    def analyze(
        self,
        position: BitPosition,
        *,
        weak: bool = False,
        time_budget: float | None = None,
    ) -> dict[int, int]:
        """Return exact scores for every legal root move.

        The optional budget applies to the whole analysis. A timeout raises
        :class:`PerfectSearchTimeoutError`; partial scores are deliberately not
        returned as if the analysis were complete.
        """
        if position.previous_player_won or has_alignment(position.current):
            raise ValueError("position is already terminal: a player won")
        if time_budget is not None and time_budget <= 0:
            raise ValueError("time_budget must be > 0")

        self._nodes = 0
        self._deadline = None if time_budget is None else time.perf_counter() + time_budget
        scores: dict[int, int] = {}
        try:
            winning = position.winning_moves_mask()
            for col in position.legal_columns():
                self._check_deadline()
                if winning & COLUMN_MASKS[col]:
                    score = (TOTAL_CELLS + 1 - position.moves) // 2
                    scores[col] = 1 if weak else score
                else:
                    scores[col] = -self._solve_score(position.played(col), weak=weak)
        finally:
            self._deadline = None
        return scores

    def best_move(
        self,
        position: BitPosition,
        *,
        weak: bool = True,
        time_budget: float | None = None,
    ) -> int:
        scores = self.analyze(position, weak=weak, time_budget=time_budget)
        if not scores:
            return -1
        best = max(scores.values())
        return next(col for col in MOVE_ORDER if scores.get(col) == best)

    def solve_root(
        self,
        position: BitPosition,
        *,
        time_budget: float = 3.0,
        strong: bool = False,
    ) -> RootResult:
        """Anytime exact move choice for interactive play.

        Root moves are weak-solved in deterministic order (most winning spots
        first, center-first on ties, transposition hint first) under one
        shared deadline. Returns a proven winning or drawing move whenever a
        proof fits the budget; a drawing move is proven only once every other
        root move is refuted. On timeout a move already proven to draw is
        played (``timeout_draw``, not proven: an unresolved move might win);
        without one the fallback is the first *not yet refuted* move in that
        order - a root move already proven losing is never returned while an
        unresolved one exists - and the fallback is still tactically safe: it
        never gifts an immediate win. Optimal whenever provable, interactive
        always.

        When ``strong=True`` and Phase 1 proves a win (or that every safe move
        loses), any remaining time in ``time_budget`` is used to refine the
        choice to the exact fastest win (or slowest loss), breaking ties
        center-first. If the budget expires during refinement, the best proven
        move found so far is returned with ``proven=True``.
        """
        if position.previous_player_won or has_alignment(position.current):
            raise ValueError("position is already terminal: a player won")
        if time_budget <= 0:
            raise ValueError("time_budget must be > 0")

        start = time.perf_counter()
        if position.is_full:
            return RootResult(-1, "proven_draw", True, 0, time.perf_counter() - start)
        wins = position.winning_moves_mask()
        if wins:
            move = next(col for col in MOVE_ORDER if wins & COLUMN_MASKS[col])
            return RootResult(move, "win_now", True, 0, time.perf_counter() - start)

        safe = position.non_losing_moves_mask()
        if safe == 0:
            # Every move loses immediately on the opponent's next turn (same
            # distance for all legal moves); pick in deterministic order.
            legal = [col for col in MOVE_ORDER if position.can_play(col)]
            move = legal[0] if legal else -1
            return RootResult(move, "all_lost", True, 0, time.perf_counter() - start)

        ordered = self._ordered_columns(position, safe, self._root_hint(position))
        self._nodes = 0
        proven_draws: set[int] = set()
        proven_losing: set[int] = set()
        unresolved = list(ordered)
        proven_win: int | None = None
        timed_out = False
        self._deadline = start + time_budget
        allowance = ROOT_NODE_ALLOWANCE
        try:
            # Interleaved proofs: each round gives every unresolved root move
            # a node allowance that grows geometrically. A cheap proof of a
            # win is then found before expensive proofs that the *other*
            # moves lose - in sequential order a winning move placed last
            # could starve behind them. Aborted searches store nothing in
            # the table, and finished subtrees are reused from it, so the
            # repeated work is bounded by the geometric growth.
            while unresolved and not timed_out and proven_win is None:
                for col in list(unresolved):
                    self._node_limit = self._nodes + allowance
                    try:
                        value = self._search(position.played(col), -1, 1)
                    except _NodeLimitReachedError:
                        continue
                    except PerfectSearchTimeoutError:
                        timed_out = True
                        break
                    finally:
                        self._node_limit = None
                    unresolved.remove(col)
                    outcome = (value > 0) - (value < 0)
                    if outcome < 0:  # opponent, to move in the child, loses
                        proven_win = col
                        break
                    if outcome == 0:
                        proven_draws.add(col)
                    else:
                        # The opponent wins from the child: this root move is
                        # refuted and must never be the timeout fallback.
                        proven_losing.add(col)
                allowance *= 4

            refinement_timed_out = False
            if proven_win is not None:
                best = proven_win
                if strong and len(ordered) > 1:
                    candidates = [
                        col
                        for col in MOVE_ORDER
                        if col in ordered and col not in proven_losing and col not in proven_draws
                    ]
                    if len(candidates) > 1:
                        max_win = (TOTAL_CELLS - 1 - position.moves) // 2
                        best, refinement_timed_out = self._refine_strong(
                            position, candidates, proven_win, min_score=1, max_score=max_win
                        )
                return RootResult(
                    best,
                    "proven_win",
                    True,
                    self._nodes,
                    time.perf_counter() - start,
                    refinement_timed_out,
                )

            if not timed_out and not proven_draws:
                best = ordered[0]
                if strong and len(ordered) > 1:
                    candidates = [col for col in MOVE_ORDER if col in ordered]
                    min_loss = -((TOTAL_CELLS - 2 - position.moves) // 2)
                    best, refinement_timed_out = self._refine_strong(
                        position, candidates, best, min_score=min_loss, max_score=-1
                    )
                return RootResult(
                    best,
                    "all_lost",
                    True,
                    self._nodes,
                    time.perf_counter() - start,
                    refinement_timed_out,
                )
        finally:
            self._deadline = None

        elapsed = time.perf_counter() - start
        if proven_draws:
            # A proven draw beats any unproven move, even on timeout; among
            # several, the deterministic root order decides.
            draw = next(col for col in ordered if col in proven_draws)
            if timed_out:
                # Proven not to lose, but an unresolved root move might win:
                # the draw is only a lower bound on the position's value.
                return RootResult(draw, "timeout_draw", False, self._nodes, elapsed)
            # Every other root move was refuted: the draw is the game value.
            return RootResult(draw, "proven_draw", True, self._nodes, elapsed)
        candidates = [col for col in ordered if col not in proven_losing]
        move = candidates[0] if candidates else ordered[0]
        return RootResult(move, "fallback", False, self._nodes, elapsed)

    def _refine_strong(
        self,
        position: BitPosition,
        candidates: list[int],
        initial_move: int,
        *,
        min_score: int,
        max_score: int,
    ) -> tuple[int, bool]:
        """Refine an already-proven move to the fastest win or slowest loss.

        Runs within the active ``self._deadline``. If the deadline expires,
        returns the best proven move discovered so far and a timeout flag.
        """
        best_move = initial_move
        try:
            best_score = -self._solve_score_in_window(
                position.played(initial_move), -max_score, -min_score
            )
            for col in candidates:
                if col == initial_move:
                    continue
                need = best_score if _MOVE_RANK[col] < _MOVE_RANK[best_move] else best_score + 1
                if need > max_score:
                    continue
                child = position.played(col)
                bound = -need
                value = self._search(child, bound, bound + 1)
                if value > bound:
                    continue
                exact_child = self._solve_score_in_window(child, -max_score, min(value, bound))
                best_move = col
                best_score = -exact_child
        except PerfectSearchTimeoutError:
            return best_move, True
        return best_move, False

    def _root_hint(self, position: BitPosition) -> int | None:
        """Best-move hint for root ordering, mirror-corrected.

        The persistent table may hold an entry for this exact position from
        an earlier turn of the same game; reusing its move as the first root
        candidate can be the difference between proving in budget and
        falling back. Symmetry-canonical entries store the move in the
        canonical orientation, so it is mirrored back when this position is
        itself the mirrored variant. Hint only - it can never change scores.
        """
        canonical = position.key == position.canonical_key
        entry = self._table_get(position.canonical_key)
        if entry is None or entry[2] is None:
            return None
        move = entry[2]
        return move if canonical else COLS - 1 - move

    def _solve_score(self, position: BitPosition, *, weak: bool) -> int:
        self._check_deadline()
        if position.winning_moves_mask():
            score = (TOTAL_CELLS + 1 - position.moves) // 2
            return 1 if weak else score

        if weak:
            # A single narrow search is enough when only the sign matters.
            # Fail-soft may return a magnitude outside [-1, 1], so normalize it
            # explicitly instead of exposing a strong-solver distance score.
            value = self._search(position, -1, 1)
            return (value > 0) - (value < 0)

        low = -((TOTAL_CELLS - position.moves) // 2)
        high = (TOTAL_CELLS + 1 - position.moves) // 2
        return self._solve_score_in_window(position, low, high)

    def _solve_score_in_window(self, position: BitPosition, low: int, high: int) -> int:
        """Null-window iterative narrowing of ``position``'s exact score in ``[low, high]``."""
        while low < high:
            med = low + (high - low) // 2
            if med <= 0 and low // 2 < med:
                med = low // 2
            elif med >= 0 and high // 2 > med:
                med = high // 2
            value = self._search(position, med, med + 1)
            if value <= med:
                high = value
            else:
                low = value
        return low

    def _check_deadline(self) -> None:
        if self._deadline is not None and time.perf_counter() >= self._deadline:
            raise PerfectSearchTimeoutError("exact search deadline expired")

    def _ordered_columns(
        self,
        position: BitPosition,
        moves_mask: int,
        tt_move: int | None,
    ) -> list[int]:
        cols = [c for c in MOVE_ORDER if moves_mask & COLUMN_MASKS[c]]

        def winning_spots(col: int) -> int:
            bit = position.move_bit(col)
            after = compute_winning_positions(position.current | bit, position.mask | bit)
            return after.bit_count()

        # Stable sort: equal winning-spot counts keep the center-first order.
        cols.sort(key=winning_spots, reverse=True)
        # Note: with a symmetry-canonical TT the stored best move may come
        # from the mirrored variant; it is only an ordering hint, so using it
        # unchanged can never change scores.
        if tt_move is not None and tt_move in cols:
            cols.remove(tt_move)
            cols.insert(0, tt_move)
        return cols

    def _negamax(self, position: BitPosition, alpha: int, beta: int) -> int:
        self._nodes += 1
        # A per-node check is acceptable in this pure-Python first version and
        # makes the public time budget a real deadline.
        self._check_deadline()
        if self._node_limit is not None and self._nodes > self._node_limit:
            raise _NodeLimitReachedError

        if position.winning_moves_mask():
            return (TOTAL_CELLS + 1 - position.moves) // 2

        possible = position.non_losing_moves_mask()
        if possible == 0:
            return -((TOTAL_CELLS - position.moves) // 2)

        if position.moves >= TOTAL_CELLS - 2:
            return 0

        alpha_in = alpha
        beta_in = beta

        # Tight mathematical bounds once neither side can win on the next ply.
        min_score = -((TOTAL_CELLS - 2 - position.moves) // 2)
        if alpha < min_score:
            alpha = min_score
            if alpha >= beta:
                return alpha

        max_score = (TOTAL_CELLS - 1 - position.moves) // 2
        if beta > max_score:
            beta = max_score
            if alpha >= beta:
                return beta

        key = position.canonical_key
        canonical = position.key == key
        table = self._table
        assert table is not None
        entry = table.get(key)
        tt_move: int | None = None
        if entry is not None:
            value, bound, tt_move = entry
            # Entries store the best move in the canonical orientation; this
            # position may be the mirrored variant, in which case the hint
            # must be mirrored back to stay a useful ordering hint.
            if tt_move is not None and not canonical:
                tt_move = COLS - 1 - tt_move
            if bound is ExactBound.EXACT:
                return value
            if bound is ExactBound.LOWER:
                alpha = max(alpha, value)
            else:
                beta = min(beta, value)
            if alpha >= beta:
                return value

        best = -100
        best_col: int | None = None
        for col in self._ordered_columns(position, possible, tt_move):
            score = -self._negamax(position.played(col), -beta, -alpha)
            if score > best:
                best = score
                best_col = col
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break

        if best <= alpha_in:
            bound = ExactBound.UPPER
        elif best >= beta_in:
            bound = ExactBound.LOWER
        else:
            bound = ExactBound.EXACT
        # Mirror the stored move into the canonical orientation (see _root_hint).
        store_move = best_col if best_col is None or canonical else COLS - 1 - best_col
        table.put(key, best, bound, store_move)
        return best


__all__ = [
    "PURE_PYTHON_ENV",
    "Backend",
    "ExactBound",
    "Outcome",
    "PerfectResult",
    "PerfectSearchTimeoutError",
    "PerfectSolver",
    "RootResult",
    "c_solver_available",
    "opening_fallback_move",
    "resolve_backend",
]
