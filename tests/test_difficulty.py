"""Tests for the difficulty registry."""

from __future__ import annotations

import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from pefforza.agent.difficulty import (
    DEFAULT_DIFFICULTY,
    DIFFICULTIES,
    DIFFICULTY_NAMES,
    HARD_BOOK_PLIES,
    ModelUnavailableError,
    bitboard_agent,
    build_opponent,
    describe_difficulties,
)
from pefforza.agent.search import BitboardSearchAgent, BitPosition, default_book
from pefforza.agent.search.book import BookEntry
from pefforza.agent.search.heuristic import evaluate_threats
from pefforza.constants import COLS
from pefforza.rules import available_columns, empty_board


def test_registry_contains_expected_tiers():
    assert {"easy", "medium", "hard", "impossible"} <= set(DIFFICULTIES)
    assert "neural" in DIFFICULTY_NAMES
    assert DEFAULT_DIFFICULTY in DIFFICULTY_NAMES


def _move(position: BitPosition, agent) -> int:
    board = position.to_board()
    return agent(board, position.to_move, available_columns(board))


def test_hard_plays_the_book_through_ply_eight_then_searches():
    """The book for the opening only; past it the tier plays by its own search."""
    calls: list[int] = []

    class Book:
        def lookup(self, position: BitPosition) -> BookEntry:
            calls.append(position.moves)
            return BookEntry(move=6, score=0)

    agent = bitboard_agent(depth=2, book=Book())
    # No threat to take or block, so the safety net stays out of it.
    at_ply_8 = BitPosition.from_moves([3, 3, 3, 3, 0, 6, 0, 6])
    at_ply_9 = at_ply_8.played(3)
    assert at_ply_8.moves == HARD_BOOK_PLIES
    assert _move(at_ply_8, agent) == 6
    engine = BitboardSearchAgent(depth=2, evaluate=evaluate_threats)
    board = at_ply_9.to_board()
    assert _move(at_ply_9, agent) == engine.search(board, at_ply_9.to_move).column
    assert calls == [HARD_BOOK_PLIES]


def test_hard_searches_from_the_first_move_without_a_book():
    engine = BitboardSearchAgent(depth=4, evaluate=evaluate_threats)
    expected = engine.search(empty_board(), 1).column
    assert _move(BitPosition.empty(), bitboard_agent(depth=4, book=None)) == expected


def test_the_book_holds_every_position_hard_asks_it_for():
    book = default_book()
    assert book is not None
    rng = random.Random(8)
    for _ in range(200):
        position = BitPosition.empty()
        while position.moves <= HARD_BOOK_PLIES and not position.winning_moves_mask():
            assert book.lookup(position) is not None
            position = position.played(rng.choice(position.legal_columns()))


@pytest.mark.parametrize("name", ["easy", "medium", "hard", "impossible"])
def test_build_opponent_returns_playable_agent(name: str):
    agent = build_opponent(name, seed=0)
    board = empty_board()
    col = agent(board, 1, list(range(COLS)))
    assert 0 <= col < COLS


def test_neural_falls_back_to_heuristic_when_model_missing(tmp_path: Path):
    bogus = tmp_path / "no-such-model.zip"
    agent = build_opponent("neural", seed=0, model_path=bogus)
    # Falls back gracefully; must still return a legal move.
    col = agent(empty_board(), 1, list(range(COLS)))
    assert 0 <= col < COLS


def test_strict_neural_refuses_a_missing_model(tmp_path: Path):
    """Evaluation and the scorecard ask for ``strict``: no heuristic stand-in."""
    with pytest.raises(ModelUnavailableError, match="Model not found"):
        build_opponent("neural", seed=0, model_path=tmp_path / "no-such-model.zip", strict=True)
    broken = tmp_path / "broken.zip"
    broken.write_bytes(b"not a zip")
    with pytest.raises(ModelUnavailableError, match="Failed to load"):
        build_opponent("neural", seed=0, model_path=broken, strict=True)
    # Strict changes nothing for the other tiers.
    assert build_opponent("medium", seed=0, strict=True)(
        empty_board(), 1, list(range(COLS))
    ) in range(COLS)


def test_scorecard_never_grades_a_stand_in_for_neural(tmp_path: Path, monkeypatch):
    import pefforza.agent.difficulty as difficulty_module
    from pefforza.scorecard.run import PROFILES, _agent

    monkeypatch.setattr(difficulty_module, "DEFAULT_MODEL_PATH", tmp_path / "missing.zip")
    with pytest.raises(ModelUnavailableError):
        _agent("neural", PROFILES["smoke"])


def test_unknown_difficulty_raises():
    with pytest.raises(ValueError):
        build_opponent("godlike")


def test_describe_difficulties_lists_all_tiers():
    text = describe_difficulties()
    for name in ("easy", "medium", "hard", "impossible", "neural"):
        assert name in text


@pytest.mark.parametrize("failure", ["missing", "import", "load"])
def test_neural_fallback_reports_medium_without_requiring_a_model(tmp_path, monkeypatch, failure):
    path = tmp_path / "model.zip"
    if failure != "missing":
        path.write_bytes(b"test fixture")

    def fail_load(*args):
        raise ValueError("Invalid checkpoint")

    module = None if failure == "import" else SimpleNamespace(PPO=SimpleNamespace(load=fail_load))
    monkeypatch.setitem(sys.modules, "stable_baselines3", module)
    notifications = []
    agent = build_opponent("neural", model_path=path, on_fallback=notifications.append)
    assert notifications == ["medium"]
    assert agent(empty_board(), 1, list(range(COLS))) == COLS // 2
