"""Exact-oracle evaluation set and grading harness."""

from __future__ import annotations

import pytest

from pefforza.agent.difficulty import exact_agent
from pefforza.agent.evaluate import heuristic_agent
from pefforza.agent.evaluate import main as evaluate_main
from pefforza.agent.oracle import (
    OraclePosition,
    load_oracle_positions,
    oracle_evaluate,
)
from pefforza.agent.search import BitPosition, default_book
from pefforza.constants import COLS, ROWS
from pefforza.rules import available_columns, check_winner


@pytest.fixture(scope="module")
def positions():
    return load_oracle_positions()


def test_grading_rules_on_a_synthetic_position():
    pos = OraclePosition(moves=(), scores=(-2, -1, 0, 1, 0, -1, -2))
    assert pos.to_move == 1
    assert pos.is_optimal(3) and pos.preserves_value(3)
    assert not pos.preserves_value(2)  # a draw squanders the win
    lost = OraclePosition(moves=(3,), scores=(-3, -2, -1, -4, -1, -2, -3))
    assert lost.to_move == 2
    assert lost.preserves_value(0) and not lost.is_optimal(0)
    assert lost.is_optimal(2) and lost.is_optimal(4)


def test_no_oracle_position_counts_twice(positions):
    """Neither by another move order nor as a mirror image."""
    keys = {BitPosition.from_moves(p.moves).canonical_key for p in positions}
    assert len(keys) == len(positions) == 686


def test_oracle_set_is_well_formed(positions):
    assert len(positions) >= 500
    assert {p.source for p in positions} == {"line", "random"}
    for pos in positions:
        board = pos.board()
        assert check_winner(board) == 0, "oracle positions must be non-terminal"
        assert len(pos.scores) == COLS
        valid = set(available_columns(board))
        assert {c for c in range(COLS) if pos.scores[c] is not None} == valid
        assert int((board != 0).sum()) == pos.ply <= ROWS * COLS - 1


def test_book_moves_match_independent_exact_scores(positions):
    """Every book answer must be exactly optimal against the oracle."""
    book = default_book()
    assert book is not None
    checked = 0
    for pos in positions:
        entry = book.lookup(BitPosition.from_moves(pos.moves))
        if entry is None:
            continue
        checked += 1
        assert pos.is_optimal(entry.move), (pos.moves, entry, pos.scores)
        assert entry.score == pos.best_score
    assert checked >= 200


def test_impossible_tier_is_perfect_on_line_positions_past_the_book(positions):
    """Endgame slice of the oracle measurement, cheap enough for every CI run;
    ``python -m pefforza.agent.evaluate --oracle --difficulty impossible``
    grades the whole set."""
    deep = [p for p in positions if p.source == "line" and p.ply >= 26]
    assert len(deep) >= 30
    report = oracle_evaluate(exact_agent(), deep)
    assert report.total.value_rate == 1.0, report.mistakes[:3]


def test_report_buckets_and_mistakes(positions):
    sample = positions[:60]
    report = oracle_evaluate(heuristic_agent(seed=0), sample)
    assert report.total.positions == len(sample)
    assert sum(b.positions for b in report.buckets.values()) == len(sample)
    assert len(report.mistakes) == report.total.positions - report.total.value_preserving
    text = str(report)
    assert "value-preserving" in text and "all" in text


def test_evaluate_cli_oracle_mode(capsys):
    assert evaluate_main(["--oracle", "--difficulty", "medium", "--oracle-source", "random"]) == 0
    out = capsys.readouterr().out
    assert "Grading medium on" in out
    assert "exactly-optimal" in out


def test_evaluate_cli_tier_match_and_bad_tier(capsys):
    assert evaluate_main(["--difficulty", "medium", "--opponent", "random", "--games", "2"]) == 0
    assert "Evaluating medium vs random" in capsys.readouterr().out
    assert evaluate_main(["--difficulty", "nope"]) == 2


def test_evaluate_cli_grades_a_positions_file(tmp_path, capsys):
    """A comparison set from build_heldout_set.py --out is graded with
    --oracle-file (review finding: the candidate workflow had no way to)."""
    import json

    from pefforza.agent.oracle import DEFAULT_HELDOUT_PATH

    data = json.loads(DEFAULT_HELDOUT_PATH.read_text(encoding="utf-8"))
    data["positions"] = data["positions"][:4]
    subset = tmp_path / "candidate_heldout.json"
    subset.write_text(json.dumps(data), encoding="utf-8")
    assert evaluate_main(["--oracle", "--difficulty", "medium", "--oracle-file", str(subset)]) == 0
    assert "Grading medium on 4 candidate_heldout.json positions" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        evaluate_main(["--oracle", "--oracle-set", "heldout", "--oracle-file", str(subset)])


def test_evaluate_cli_plays_tier_against_tier(capsys):
    """Review finding: `hard` could not be chosen as the opposing side."""
    assert evaluate_main(["--difficulty", "medium", "--opponent", "hard", "--games", "2"]) == 0
    assert "Evaluating medium vs hard over 2 games" in capsys.readouterr().out


def test_evaluate_cli_refuses_neural_without_its_model(tmp_path, monkeypatch, capsys):
    """Review finding: a missing checkpoint graded the heuristic as `neural`
    and exited 0. Evaluation is strict; only gameplay falls back."""
    import pefforza.agent.difficulty as difficulty_module

    missing = tmp_path / "missing.zip"
    args = ["--oracle", "--oracle-set", "heldout", "--oracle-stride", "1000"]
    assert evaluate_main([*args, "--difficulty", "neural", "--model", str(missing)]) == 2
    assert "Grading neural" not in capsys.readouterr().out
    # The same for the bundled checkpoint as the opponent.
    monkeypatch.setattr(difficulty_module, "DEFAULT_MODEL_PATH", missing)
    assert evaluate_main(["--difficulty", "medium", "--opponent", "neural", "--games", "2"]) == 2


def test_out_of_range_moves_are_never_graded_as_good():
    """Review finding: scores[-1] graded column 7 for an agent answering -1."""
    position = next(p for p in load_oracle_positions() if p.scores[-1] is not None)
    for move in (-1, -7, COLS, 99):
        assert not position.is_optimal(move)
        assert not position.preserves_value(move)
