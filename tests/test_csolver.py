"""The compiled search core (``pefforza._csolver``) against the Python reference.

The C search is a port of ``PerfectSolver._negamax``: with the same table
size it must visit exactly the same nodes and return exactly the same
values, so every comparison below checks node counts as well as scores.

Without a C compiler the extension is not built and these tests skip; CI
sets ``PEFFORZA_REQUIRE_CSOLVER=1`` so a missing extension fails there
instead of skipping.
"""

from __future__ import annotations

import os
import sys
import threading
import time

import pytest

from pefforza.agent.oracle import DEFAULT_HELDOUT_PATH, load_oracle_positions
from pefforza.agent.search import BitPosition, PerfectSearchTimeoutError, PerfectSolver
from pefforza.agent.search import perfect as perfect_module
from pefforza.agent.search.perfect import c_solver_available, resolve_backend

if os.environ.get("PEFFORZA_REQUIRE_CSOLVER") == "1":
    from pefforza import _csolver
else:
    _csolver = pytest.importorskip("pefforza._csolver")


def _positions(source: str, *, plies: range, step: int) -> list[BitPosition]:
    path = DEFAULT_HELDOUT_PATH if source == "heldout" else None
    items = load_oracle_positions(path) if path else load_oracle_positions()
    out = []
    for item in items:
        if item.ply in plies:
            pos = BitPosition.from_moves(item.moves)
            if not pos.previous_player_won:
                out.append(pos)
    return out[::step]


# An oracle position at ply 20: not terminal, no immediate win, a real search.
MIDGAME = BitPosition.from_moves([3, 1, 1, 3, 3, 4, 3, 4, 3, 3, 4, 4, 6, 1, 4, 2, 4, 6, 2, 2])


def _pair(bits: int) -> tuple[PerfectSolver, PerfectSolver]:
    return PerfectSolver(bits, backend="python"), PerfectSolver(bits, backend="c")


# ----------------------------------------------------------- same search


@pytest.mark.parametrize("bits", [10, 16])  # 2^10 entries: constant collisions
def test_same_scores_and_nodes_as_the_python_search(bits):
    positions = _positions("oracle", plies=range(20, 42), step=7)
    positions += _positions("heldout", plies=range(24, 31), step=30)
    assert len(positions) >= 30
    for pos in positions:
        python, c = _pair(bits)
        for weak in (True, False):
            expected, got = python.solve(pos, weak=weak), c.solve(pos, weak=weak)
            assert (got.score, got.nodes) == (expected.score, expected.nodes), pos
        # The table now holds the same entries: the root hint agrees too.
        assert c._root_hint(pos) == python._root_hint(pos)


def test_table_slots_depend_on_every_column():
    # Indexing by the key's low bits used only the leftmost columns, so nearly
    # every lookup met another position's entry. 3,000 keys hashed into 65,536
    # slots should share few of them (about 70 expected).
    table = perfect_module._TranspositionTable(16)
    keys = {p.canonical_key for p in _positions("heldout", plies=range(42), step=1)}
    slots = {table._index(key) for key in keys}
    assert len(keys) == 3000
    assert all(0 <= slot < 1 << 16 for slot in slots)
    assert len(slots) > 0.95 * len(keys)


def test_same_analysis_and_root_decisions():
    for pos in _positions("oracle", plies=range(24, 42), step=15):
        python, c = _pair(14)
        assert c.analyze(pos) == python.analyze(pos)
        python, c = _pair(14)
        # Budgets far above any proof here: the outcome depends on nodes only.
        expected = python.solve_root(pos, time_budget=3600)
        got = c.solve_root(pos, time_budget=3600)
        assert (got.move, got.outcome, got.proven, got.nodes) == (
            expected.move,
            expected.outcome,
            expected.proven,
            expected.nodes,
        )


def test_node_limit_matches_the_python_search():
    # solve_root's interleaved rounds stop each root move after a node
    # allowance; identical node counts above show the limit is honoured, and
    # here the raw call reports it.
    pos = BitPosition.empty()
    core = _csolver.Solver(12)
    status, value, nodes = core.negamax(pos.current, pos.mask, pos.moves, -1, 1, 500)
    assert (status, value, nodes) == (_csolver.STATUS_NODE_LIMIT, 0, 501)
    assert core.get(pos.canonical_key) is None  # an aborted search stores nothing


def test_status_codes_match_the_python_side():
    assert _csolver.STATUS_OK == 0
    assert _csolver.STATUS_NODE_LIMIT == perfect_module._STATUS_NODE_LIMIT
    assert _csolver.STATUS_TIMEOUT == perfect_module._STATUS_TIMEOUT


# ------------------------------------------------------------- deadlines


def test_an_expired_deadline_stops_at_once():
    pos = BitPosition.empty()
    core = _csolver.Solver(12)
    assert core.negamax(pos.current, pos.mask, 0, -1, 1, 0, 0.0) == (
        _csolver.STATUS_TIMEOUT,
        0,
        1,
    )


def test_the_deadline_bounds_a_hard_search():
    solver = PerfectSolver(16, backend="c")
    start = time.perf_counter()
    with pytest.raises(PerfectSearchTimeoutError):
        solver.solve(BitPosition.empty(), weak=True, time_budget=0.2)
    assert time.perf_counter() - start < 1.0
    # solve_root turns the timeout into a tactically-safe fallback.
    result = solver.solve_root(BitPosition.empty(), time_budget=0.2)
    assert (result.outcome, result.proven, result.move) == ("fallback", False, 3)


@pytest.mark.parametrize("call", ["get", "clear", "init", "negamax"])
def test_the_search_releases_the_gil_and_refuses_other_calls(call):
    # While one thread searches (without the GIL), any other call on the same
    # solver is refused: get could read a half-written entry, clear and
    # __init__ would wipe or free the table under the search. A call that
    # lands before the search starts succeeds harmlessly; the loop retries.
    solver = _csolver.Solver(16)
    pos = BitPosition.empty()
    result: list[tuple[int, int, int]] = []
    attempt = {
        "get": lambda: solver.get(pos.canonical_key),
        "clear": solver.clear,
        "init": lambda: solver.__init__(16),
        "negamax": lambda: solver.negamax(pos.current, pos.mask, 0, -1, 1, 1),
    }[call]

    def search() -> None:
        result.append(solver.negamax(pos.current, pos.mask, 0, -1, 1, 0, 1.0))

    thread = threading.Thread(target=search)
    thread.start()
    refused = False
    while thread.is_alive():  # this loop only runs because the GIL is free
        try:
            attempt()
        except RuntimeError as exc:
            assert "another thread" in str(exc)
            refused = True
            break
        time.sleep(0.001)
    thread.join()
    assert refused
    assert result[0][0] == _csolver.STATUS_TIMEOUT
    assert solver.table_size_bits == 16


# ------------------------------------------------------------ the module


def test_table_access_and_validation():
    core = _csolver.Solver(10)
    assert core.table_size_bits == 10
    pos = MIDGAME
    status, value, _nodes = core.negamax(pos.current, pos.mask, pos.moves, -1, 1)
    assert status == _csolver.STATUS_OK
    entry = core.get(pos.canonical_key)
    assert entry is not None and entry[0] == value and entry[1] in (0, 1, 2)
    core.clear()
    assert core.get(pos.canonical_key) is None
    with pytest.raises(ValueError, match="valid"):
        core.negamax(1, 0, 0, -1, 1)  # a stone outside the mask
    with pytest.raises(ValueError, match="valid"):
        core.negamax(0, 1, 2, -1, 1)  # mask with one stone, moves = 2
    with pytest.raises(ValueError, match="alpha"):
        core.negamax(0, 0, 0, 1, 1)
    # Out-of-range ints raise instead of wrapping around into a bitboard.
    with pytest.raises(OverflowError):
        core.negamax(-1, 0, 0, -1, 1)
    with pytest.raises(OverflowError):
        core.negamax(0, 1 << 64, 0, -1, 1)
    with pytest.raises(ValueError, match="node_limit"):
        core.negamax(0, 0, 0, -1, 1, -5)
    with pytest.raises(ValueError, match="NaN"):
        core.negamax(0, 0, 0, -1, 1, 0, float("nan"))
    with pytest.raises(ValueError, match="table_size_bits"):
        _csolver.Solver(3)
    with pytest.raises(RuntimeError, match="initialized"):
        _csolver.Solver.__new__(_csolver.Solver).get(0)


@pytest.mark.skipif(sys.maxsize > 2**32, reason="needs a 32-bit size_t")
def test_a_table_too_large_for_the_address_space_is_refused():
    """Review finding: 2^29 entries of 8 bytes wrap to 0 on 32-bit builds."""
    with pytest.raises(OverflowError, match="table_size_bits=29"):
        _csolver.Solver(29)


def test_backend_selection(monkeypatch):
    monkeypatch.delenv("PEFFORZA_PURE_PYTHON", raising=False)
    assert c_solver_available()
    assert resolve_backend("auto") == "c"
    assert PerfectSolver().backend == "c"
    assert PerfectSolver(backend="python").backend == "python"
    monkeypatch.setenv("PEFFORZA_PURE_PYTHON", "1")
    assert resolve_backend() == "python"
    monkeypatch.setenv("PEFFORZA_PURE_PYTHON", "0")
    assert resolve_backend() == "c"
    with pytest.raises(ValueError, match="backend"):
        resolve_backend("fortran")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="size_bits"):
        PerfectSolver(3, backend="c")
    monkeypatch.setattr(perfect_module, "_csolver", None)
    assert not c_solver_available()
    assert resolve_backend("auto") == "python"
    with pytest.raises(RuntimeError, match="not built"):
        resolve_backend("c")


def test_a_missing_extension_is_silent_and_a_broken_one_is_logged(monkeypatch, caplog):
    def missing(name):
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    def broken(name):
        raise ImportError("DLL load failed while importing _csolver")

    monkeypatch.setattr(perfect_module.importlib, "import_module", missing)
    with caplog.at_level("WARNING", logger=perfect_module.__name__):
        assert perfect_module._load_csolver() is None
    assert not caplog.records
    monkeypatch.setattr(perfect_module.importlib, "import_module", broken)
    with caplog.at_level("WARNING", logger=perfect_module.__name__):
        assert perfect_module._load_csolver() is None
    assert "DLL load failed" in caplog.text


def test_an_exhausted_node_limit_stops_at_the_first_node_on_both_backends():
    # The Python search counts one node and stops when the limit is already
    # used up; the C dispatch must not start a search at all.
    for solver in _pair(12):
        solver._nodes = 10
        solver._node_limit = 10
        with pytest.raises(perfect_module._NodeLimitReachedError):
            solver._search(MIDGAME, -1, 1)
        assert solver._nodes == 11


def test_clear_cache_on_both_backends():
    pos = MIDGAME
    for solver in _pair(12):
        solver.solve(pos, weak=True)
        assert solver._table_get(pos.canonical_key) is not None
        solver.clear_cache()
        assert solver._table_get(pos.canonical_key) is None
