"""PR5 tests: the exact-solver ``impossible`` tier and its opening strategy.

Covers the anytime ``solve_root`` provenance contract (proven win / draw /
loss, timeout fallback that never returns a refuted move), the deterministic
tactically-safe fallback, the scaled opening probe, and the tier wiring in
the difficulty registry. Timeout paths are exercised with a scripted search
- never with real timing.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from pefforza.agent.difficulty import (
    DEADLINE_MARGIN,
    EXACT_SOLVE_MIN_PLIES,
    MIN_SEARCH_BUDGET,
    ExactAgent,
    build_opponent,
    deadline_margin,
    exact_agent,
)
from pefforza.agent.oracle import DEFAULT_HELDOUT_PATH, load_oracle_positions
from pefforza.agent.search import (
    BitPosition,
    PerfectSearchTimeoutError,
    PerfectSolver,
    opening_fallback_move,
)
from pefforza.agent.search.bitboard import (
    COLUMN_MASKS,
    MOVE_ORDER,
    compute_winning_positions,
)
from pefforza.constants import COLS
from pefforza.rules import available_columns, empty_board, next_open_row

# Late-game positions with independently verified strong scores
# (cross-checked against a brute-force reference during development).
KNOWN_WIN = "12653346553665641172561773334152"  # strong score +1
KNOWN_DRAW = "11147773432527414565547711452253"  # strong score 0
KNOWN_LOSS = "4322644436262111677772276567334"  # strong score -3


def _from_moves(digits: str) -> BitPosition:
    return BitPosition.from_moves(int(ch) - 1 for ch in digits)


def _quiet_positions(seed: int = 7, count: int = 8) -> list[BitPosition]:
    """Deep, tactically open positions (>= 16 plies) for fallback checks."""
    rng = random.Random(seed)
    out: list[BitPosition] = []
    while len(out) < count:
        pos = BitPosition.empty()
        for _ in range(rng.randint(16, 24)):
            legal = pos.legal_columns(center_first=False)
            if not legal:
                break
            pos = pos.played(rng.choice(legal))
            if pos.previous_player_won:
                break
        if pos.previous_player_won or pos.is_full:
            continue
        if pos.winning_moves_mask() or pos.non_losing_moves_mask() == 0:
            continue
        out.append(pos)
    return out


class _ScriptedRootSolver(PerfectSolver):
    """Overrides the root-level search with scripted outcomes.

    ``script`` maps a root column to the value the child search should
    report (from the child's perspective) or the string "timeout". Deeper
    searches would defeat the purpose, so every root child resolves
    immediately; no real timing is involved. It overrides the pure-Python
    search, so it forces that backend.
    """

    def __init__(self, root: BitPosition, script: dict[int, int | str]) -> None:
        super().__init__(table_size_bits=8, backend="python")
        self._children = {root.played(c).key: c for c in root.legal_columns(center_first=False)}
        self._script = script

    def _negamax(self, position: BitPosition, alpha: int, beta: int) -> int:
        col = self._children.get(position.key)
        if col is None:
            return super()._negamax(position, alpha, beta)
        outcome = self._script[col]
        if outcome == "timeout":
            raise PerfectSearchTimeoutError("scripted timeout")
        return int(outcome)


# ------------------------------------------------------------ opening fallback
def test_opening_fallback_on_empty_board_is_center():
    assert opening_fallback_move(BitPosition.empty()) == COLS // 2


def test_opening_fallback_takes_an_immediate_win():
    pos = BitPosition.from_moves([0, 6, 0, 6, 0, 6])  # red three-stack col 0
    assert opening_fallback_move(pos) == 0


def test_opening_fallback_never_gifts_a_win():
    for pos in _quiet_positions():
        move = opening_fallback_move(pos)
        child = pos.played(move)
        assert child.winning_moves_mask() == 0


# ------------------------------------------------------------------ solve_root
def test_solve_root_takes_immediate_win():
    pos = BitPosition.from_moves([0, 6, 0, 6, 0, 6])
    result = PerfectSolver(table_size_bits=14).solve_root(pos, time_budget=5)
    assert result.move == 0
    assert result.outcome == "win_now"
    assert result.proven


def test_solve_root_proves_the_known_win():
    result = PerfectSolver(table_size_bits=14).solve_root(_from_moves(KNOWN_WIN), time_budget=5)
    assert result.outcome in {"win_now", "proven_win"}
    assert result.proven


def test_solve_root_proves_the_known_draw():
    result = PerfectSolver(table_size_bits=14).solve_root(_from_moves(KNOWN_DRAW), time_budget=5)
    assert result.outcome == "proven_draw"
    assert result.proven


def test_solve_root_reports_the_known_loss():
    result = PerfectSolver(table_size_bits=14).solve_root(_from_moves(KNOWN_LOSS), time_budget=5)
    assert result.outcome == "all_lost"
    assert result.proven
    assert 0 <= result.move < COLS


def test_solve_root_falls_back_under_a_tiny_budget():
    pos = _quiet_positions()[0]
    result = PerfectSolver(table_size_bits=14).solve_root(pos, time_budget=1e-9)
    assert result.outcome == "fallback"
    assert not result.proven
    # The fallback must still be safe: no immediate win for the opponent.
    assert pos.played(result.move).winning_moves_mask() == 0


def test_solve_root_is_deterministic_on_provable_positions():
    pos = _from_moves(KNOWN_DRAW)
    a = PerfectSolver(table_size_bits=14).solve_root(pos, time_budget=5)
    b = PerfectSolver(table_size_bits=14).solve_root(pos, time_budget=5)
    assert (a.move, a.outcome, a.nodes) == (b.move, b.outcome, b.nodes)


# --------------------------------------------------- timeout-path regression
def _root_order(pos: BitPosition) -> list[int]:
    """Mirror of ``PerfectSolver._ordered_columns`` (no TT hint): the scripted
    tests need to know which root move is searched first."""
    safe = pos.non_losing_moves_mask()
    cols = [c for c in MOVE_ORDER if safe & COLUMN_MASKS[c]]

    def spots(col: int) -> int:
        bit = pos.move_bit(col)
        return compute_winning_positions(pos.current | bit, pos.mask | bit).bit_count()

    cols.sort(key=spots, reverse=True)  # stable: ties keep center-first order
    return cols


def test_timeout_never_returns_a_refuted_root_move():
    """Regression for the PR5 review bug: on timeout the fallback was
    ``ordered[0]``, which could be a root move already *proven losing*.

    Scripted: every root child is a proven loss except one, whose search
    times out. The only unresolved move is the survivor, so the fallback
    must be it - never a refuted column, whatever the ordering.
    """
    pos = _quiet_positions()[0]
    legal = pos.legal_columns(center_first=False)
    assert len(legal) >= 3
    survivor = legal[2]
    script: dict[int, int | str] = {col: ("timeout" if col == survivor else 1) for col in legal}
    result = _ScriptedRootSolver(pos, script).solve_root(pos, time_budget=1.0)
    assert result.outcome == "fallback"
    assert not result.proven
    assert result.move == survivor


def test_refuted_then_timeout_returns_first_unresolved():
    """The exact scenario from the review: the first searched root move is
    refuted (proven loss), the second times out. The fallback must be the
    first *unresolved* move - never the refuted one."""
    pos = next(p for p in _quiet_positions() if len(_root_order(p)) >= 3)
    order = _root_order(pos)
    assert len(order) >= 3
    script: dict[int, int | str] = {
        col: (1 if i != 1 else "timeout") for i, col in enumerate(order)
    }
    result = _ScriptedRootSolver(pos, script).solve_root(pos, time_budget=1.0)
    assert result.outcome == "fallback"
    # The interrupted move stays unresolved and is preferred over every
    # refuted one; the refuted order[0] must never come back.
    assert result.move == order[1]
    assert result.move != order[0]


def test_timeout_prefers_proven_draw_over_unresolved():
    """Every root move is a proven draw except the last one searched, which
    times out: the proven draw found before the deadline must be returned
    rather than the unresolved survivor - but not as a proof of the game
    value, because the survivor might win (review finding: the scorecard
    counted such moves as proven)."""
    pos = next(p for p in _quiet_positions() if len(_root_order(p)) >= 3)
    order = _root_order(pos)
    assert len(order) >= 3
    survivor = order[-1]
    script: dict[int, int | str] = {col: ("timeout" if col == survivor else 0) for col in order}
    result = _ScriptedRootSolver(pos, script).solve_root(pos, time_budget=1.0)
    assert result.outcome == "timeout_draw"
    assert not result.proven
    assert result.move != survivor


def test_draw_is_proven_once_every_other_root_move_is_refuted():
    pos = next(p for p in _quiet_positions() if len(_root_order(p)) >= 3)
    order = _root_order(pos)
    script: dict[int, int | str] = {col: (0 if i == 1 else 1) for i, col in enumerate(order)}
    result = _ScriptedRootSolver(pos, script).solve_root(pos, time_budget=1.0)
    assert result.outcome == "proven_draw"
    assert result.proven
    assert result.move == order[1]


# The review's reproduction: a held-out position where the side to move wins
# (columns 1 and 2, one-based) and column 3 draws. The draw proof is cheap and
# the win proofs are not, so under a tiny budget the old code returned the
# draw as "proven_draw".
WIN_WITH_CHEAP_DRAW = "1444463654455355512"


def test_timeout_draw_in_a_won_position_is_not_reported_as_proven():
    pos = _from_moves(WIN_WITH_CHEAP_DRAW)
    scores = PerfectSolver(table_size_bits=21).analyze(pos, weak=True)
    assert max(scores.values()) == 1 and scores[2] == 0
    assert _root_order(pos)[0] == 2  # the draw is searched first
    # Scripted, not timed: each child reports its true value (from the
    # child's side), except the winning moves, whose proofs time out.
    script: dict[int, int | str] = {
        col: "timeout" if score > 0 else -score for col, score in scores.items()
    }
    result = _ScriptedRootSolver(pos, script).solve_root(pos, time_budget=1.0)
    assert (result.move, result.outcome, result.proven) == (2, "timeout_draw", False)


def test_exact_agent_logs_and_counts_a_timeout_draw(monkeypatch, caplog):
    import logging

    from pefforza.agent.search import RootResult

    caplog.set_level(logging.INFO, logger="pefforza.agent.difficulty")
    agent = ExactAgent(time_budget=1.0, book=None)
    monkeypatch.setattr(
        agent.solver,
        "solve_root",
        lambda position, *, time_budget, strong=False: RootResult(
            2, "timeout_draw", False, 10, 0.5
        ),
    )
    pos = _from_moves(WIN_WITH_CHEAP_DRAW)
    assert agent(pos.to_board(), pos.to_move, list(range(COLS))) == 2
    assert agent.last_decision is not None
    assert (agent.last_decision.source, agent.last_decision.outcome) == ("fallback", "timeout_draw")
    (record,) = caplog.records
    assert "playing a move proven to draw at least, column 3" in record.getMessage()


# ------------------------------------------------------------- tier wiring
def test_impossible_tier_blocks_an_immediate_threat():
    agent = build_opponent("impossible", seed=0)
    board = empty_board()
    for c in (0, 1, 2):  # human (P1) three in a row; AI (P2) must block
        board[next_open_row(board, c), c] = 1
    valid = [c for c in range(COLS) if board[0, c] == 0]
    assert agent(board, 2, valid) == 3


def test_impossible_tier_takes_an_immediate_win():
    agent = build_opponent("impossible", seed=0)
    board = empty_board()
    for c, player in ((0, 2), (6, 1), (0, 2), (6, 1), (0, 2), (6, 1)):
        board[next_open_row(board, c), c] = player
    valid = [c for c in range(COLS) if board[0, c] == 0]
    assert agent(board, 2, valid) == 0


def test_impossible_opening_returns_center_quickly():
    """The empty board is a book position: answered at once with the center
    column, whatever the budget and the search backend."""
    agent = exact_agent(time_budget=30.0)  # never spent: the book answers
    board = empty_board()
    valid = list(range(COLS))
    assert agent(board, 1, valid) == COLS // 2


def test_opening_probe_still_proves_cheap_shallow_positions(monkeypatch):
    """A shallow position whose proof fits the probe budget must get the
    proven move, not the fallback - "proven-optimal whenever the proof
    fits" includes sub-floor positions (PR5 review finding). The probe
    budget is raised via monkeypatch so the assertion is structural, not
    a race against CI hardware. The probe applies to the pure-Python search
    only, so this forces it."""
    import pefforza.agent.difficulty as difficulty_module

    monkeypatch.setenv("PEFFORZA_PURE_PYTHON", "1")
    sequence = [3, 4, 1, 4, 3, 0, 2, 1, 1, 5, 1, 5, 6]
    pos = BitPosition.from_moves(sequence)
    assert pos.moves < EXACT_SOLVE_MIN_PLIES
    board = pos.to_board()

    expected = PerfectSolver(table_size_bits=21).solve_root(pos, time_budget=2.0)
    assert expected.outcome == "proven_win"

    monkeypatch.setattr(difficulty_module, "OPENING_PROBE_BUDGET", 2.0)
    agent = exact_agent(time_budget=30.0)  # full budget irrelevant: probe path
    assert agent(board, pos.to_move, list(range(COLS))) == expected.move


def _spy_budgets(monkeypatch, agent: ExactAgent) -> list[float]:
    """Record every budget ``agent`` hands its solver."""
    budgets: list[float] = []
    real = agent.solver.solve_root

    def spy(position: BitPosition, *, time_budget: float = 3.0, strong: bool = False):
        budgets.append(time_budget)
        return real(position, time_budget=time_budget, strong=strong)

    monkeypatch.setattr(agent.solver, "solve_root", spy)
    return budgets


def test_compiled_search_gets_the_full_budget_below_the_floor(monkeypatch):
    """With the C search there is no probe: shallow off-book positions get
    the whole budget (less the deadline margin), because it proves most of
    them in time."""
    pytest.importorskip("pefforza._csolver")
    monkeypatch.delenv("PEFFORZA_PURE_PYTHON", raising=False)
    agent = ExactAgent(time_budget=1.25, book=None)
    assert agent.solver.backend == "c"
    budgets = _spy_budgets(monkeypatch, agent)
    pos = BitPosition.from_moves([3, 3, 2])
    assert pos.moves < EXACT_SOLVE_MIN_PLIES
    agent(pos.to_board(), pos.to_move, list(range(COLS)))
    # Not the 50 ms probe; the lower bound only rules that out, so a stalled
    # runner cannot fail it.
    (budget,) = budgets
    assert 1.25 / 2 < budget <= 1.25 - DEADLINE_MARGIN


def test_deadline_margin_is_capped_for_small_budgets():
    assert deadline_margin(3.0) == DEADLINE_MARGIN
    assert deadline_margin(0.2) == pytest.approx(0.05)
    assert deadline_margin(0.04) == pytest.approx(0.01)


def test_search_stops_a_margin_before_the_move_budget(monkeypatch):
    """The budget bounds the whole move: the solver is handed what is left
    of it minus the margin, so the answer arrives before the budget ends."""
    agent = ExactAgent(time_budget=2.0, book=None)
    budgets = _spy_budgets(monkeypatch, agent)
    pos = _from_moves(KNOWN_WIN)
    assert pos.moves >= EXACT_SOLVE_MIN_PLIES  # full budget on both backends
    agent(pos.to_board(), pos.to_move, list(range(COLS)))
    (budget,) = budgets
    assert 0 < budget <= 2.0 - DEADLINE_MARGIN


def test_a_spent_budget_still_returns_a_legal_safe_move(monkeypatch):
    """A budget of microseconds is spent before the search starts: the
    solver gets the token budget and answers with its fallback at once."""
    agent = ExactAgent(time_budget=1e-7, book=None)
    budgets = _spy_budgets(monkeypatch, agent)
    pos = BitPosition.from_moves([3, 3])
    move = agent(pos.to_board(), pos.to_move, list(range(COLS)))
    assert budgets == [MIN_SEARCH_BUDGET]
    assert move == opening_fallback_move(pos)
    assert agent.last_decision is not None and agent.last_decision.source == "fallback"


def test_impossible_floor_constant_covers_the_deep_opening():
    # The floor must sit deep enough that no known-weak-solvable position is
    # below it: sanity-check it against the documented benchmark boundary.
    assert EXACT_SOLVE_MIN_PLIES >= 12
    assert EXACT_SOLVE_MIN_PLIES < 20


def test_exact_agent_plays_proven_optimal_above_the_floor():
    """Above the floor the tier's move must preserve the game value."""
    pos = _from_moves(KNOWN_WIN)  # to-move player has a forced win
    assert pos.moves >= EXACT_SOLVE_MIN_PLIES
    board = pos.to_board()
    agent = exact_agent(time_budget=5)
    move = agent(board, pos.to_move, [c for c in range(COLS) if board[0, c] == 0])
    child = BitPosition.from_board(board, to_move=pos.to_move).played(move)
    # The chosen move keeps the forced win: the opponent now stands lost.
    assert PerfectSolver(table_size_bits=14).solve(child, weak=True).score == -1


def test_exact_agent_fallback_respects_column_mask():
    """When the chosen column is somehow not in the caller's valid list, the
    agent must still return a legal fallback (defense-in-depth contract)."""
    agent = exact_agent(time_budget=0.05)
    board = empty_board()
    assert agent(board, 1, [2]) == 2


def test_solve_root_strong_picks_fastest_win_and_slowest_loss():
    solver = PerfectSolver(table_size_bits=16)

    # Winning position where weak search stops at a slower win (col 2, +3),
    # while strong refinement finds the fastest win (col 5, +4, center-first over col 0).
    win_pos = BitPosition.from_moves(
        [0, 6, 3, 3, 1, 2, 1, 1, 1, 2, 3, 3, 3, 5, 5, 4, 5, 1, 2, 5, 3, 6, 1, 2]
    )
    weak_res = solver.solve_root(win_pos, time_budget=3.0, strong=False)
    strong_res = solver.solve_root(win_pos, time_budget=3.0, strong=True)
    assert weak_res.outcome == "proven_win" and weak_res.proven
    assert strong_res.outcome == "proven_win" and strong_res.proven
    assert strong_res.move == solver.best_move(win_pos, weak=False) == 5

    # Losing position where weak search returns the first ordered move (col 3, -3),
    # while strong refinement picks the slowest loss (col 4, -2, center-first).
    loss_pos = BitPosition.from_moves(
        [1, 2, 1, 1, 2, 1, 2, 1, 1, 4, 0, 5, 3, 3, 2, 2, 4, 2, 5, 5, 4, 4, 6, 5]
    )
    strong_loss = solver.solve_root(loss_pos, time_budget=3.0, strong=True)
    assert strong_loss.outcome == "all_lost" and strong_loss.proven
    assert strong_loss.move == solver.best_move(loss_pos, weak=False) == 4


def test_solve_root_strong_keeps_proven_win_when_refinement_times_out(monkeypatch):
    """If the deadline expires during strong refinement, the already-proven
    winning move from Phase 1 is preserved with proven=True."""
    from pefforza.agent.search.perfect import PerfectSearchTimeoutError

    solver = PerfectSolver(table_size_bits=14)
    win_pos = BitPosition.from_moves(
        [0, 6, 3, 3, 1, 2, 1, 1, 1, 2, 3, 3, 3, 5, 5, 4, 5, 1, 2, 5, 3, 6, 1, 2]
    )

    def timeout_refine(*_args, **_kwargs):
        raise PerfectSearchTimeoutError("refinement budget exhausted")

    monkeypatch.setattr(solver, "_solve_score_in_window", timeout_refine)
    result = solver.solve_root(win_pos, time_budget=3.0, strong=True)
    assert result.proven and result.outcome == "proven_win"
    assert result.refinement_timed_out
    assert solver.solve(win_pos.played(result.move), weak=True).score == -1


def test_exact_agent_strong_mode_uses_strong_refinement():
    win_pos = BitPosition.from_moves(
        [0, 6, 3, 3, 1, 2, 1, 1, 1, 2, 3, 3, 3, 5, 5, 4, 5, 1, 2, 5, 3, 6, 1, 2]
    )
    board = win_pos.to_board()
    valid = [c for c in range(COLS) if board[0, c] == 0]
    agent = exact_agent(time_budget=3.0, book=None, strong=True)
    assert agent(board, win_pos.to_move, valid) == 5


def test_strong_is_the_default_only_with_the_compiled_search(monkeypatch):
    monkeypatch.setenv("PEFFORZA_PURE_PYTHON", "1")
    assert ExactAgent(book=None).strong is False
    assert ExactAgent(book=None, strong=True).strong is True
    pytest.importorskip("pefforza._csolver")
    monkeypatch.delenv("PEFFORZA_PURE_PYTHON")
    assert ExactAgent(book=None).strong is True
    assert ExactAgent(book=None, strong=False).strong is False


def test_impossible_plays_the_exactly_best_move_past_the_book():
    """As shipped, on held-out positions deep enough to prove in milliseconds."""
    pytest.importorskip("pefforza._csolver")
    agent = ExactAgent()
    if not agent.strong:
        pytest.skip("pure-Python search: only the win/draw/loss value is proven")
    positions = [p for p in load_oracle_positions(DEFAULT_HELDOUT_PATH) if p.ply >= 18][::20]
    assert len(positions) > 50
    for position in positions:
        board = position.board()
        move = agent(board, position.to_move, available_columns(board))
        assert agent.last_decision is not None and agent.last_decision.source == "proven"
        assert position.is_optimal(move), position.moves


def test_dunder_version_matches_installed_metadata():
    from importlib.metadata import version

    import pefforza

    assert pefforza.__version__ == version("pefforza")


def test_exact_root_rejects_finished_wins():
    position = BitPosition.from_moves([0, 6, 1, 6, 2, 6, 3])
    with pytest.raises(ValueError, match="terminal"):
        PerfectSolver(table_size_bits=8).solve_root(position)
    assert opening_fallback_move(position) == -1


def test_exact_root_reports_full_board_as_a_draw():
    board = np.array(
        [[1, 1, 2, 2, 1, 1, 2], [2, 2, 1, 1, 2, 2, 1]] * 3,
        dtype=np.int8,
    )
    position = BitPosition.from_board(board, to_move=1)
    assert position.is_full and not position.previous_player_won
    result = PerfectSolver(table_size_bits=8).solve_root(position)
    assert (result.move, result.outcome, result.proven) == (-1, "proven_draw", True)


def test_opening_probe_honors_a_smaller_caller_budget(monkeypatch):
    budgets = []

    def solve_root(self, position, *, time_budget, strong=False):
        from pefforza.agent.search.perfect import RootResult

        budgets.append(time_budget)
        return RootResult(3, "fallback", False, 0, 0)

    monkeypatch.setattr(PerfectSolver, "solve_root", solve_root)
    agent = exact_agent(time_budget=0.001, book=None)
    assert agent(empty_board(), 1, list(range(COLS))) == 3
    assert len(budgets) == 1 and 0 < budgets[0] <= 0.001
