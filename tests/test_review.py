"""Game review uses proof, not a heuristic or a preferred move."""

from concurrent.futures import CancelledError
from threading import Event

import pytest

from pefforza.agent.search.bitboard import BitPosition
from pefforza.agent.search.book import OpeningBook
from pefforza.agent.search.perfect import PerfectSearchTimeoutError, PerfectSolver
from pefforza.cli import review


def test_replay_round_trip_and_book_outcome(capsys):
    assert review.replay_code([3, 3, 2, 2, 1, 1, 0]) == "4433221"
    assert review.review("4") == ([], [])
    assert review.review("1") == ([review.TurningPoint(1, 1, 4, -1, 1)], [])
    assert review.main(["4433221"]) == 0
    output = capsys.readouterr().out
    assert "First turning point with perfect play at move 3." in output
    assert "On move 3, X played column 3 (loss). Try 4 for a win." in output
    assert "On move 4, O" in output
    assert "Before move 3" in output and "Alternative line: 444" in output
    assert "Retry move 3 as X: pefforza-cli --position 44" in output
    assert "Retry move 3 as X: pefforza-gui --position 44" in output
    assert review.main(["1"]) == 0
    assert capsys.readouterr().out.endswith("Retry move 1 as X: pefforza-gui\n")
    assert review.main(["4"]) == 0
    assert "Every move preserved" in capsys.readouterr().out


def test_winning_game_and_forced_losses_can_both_be_optimal(capsys):
    # X wins vertically. O was already lost on each turn, even with a better defence.
    assert review.review("4141414") == ([], [])
    assert review.main(["4141414"]) == 0
    assert capsys.readouterr().out.strip() == "Every move preserved the best outcome."


def test_book_scores_for_both_movers_and_retry_for_x_only():
    assert review.review("4343434") == (
        [review.TurningPoint(3, 4, 6, 0, 1), review.TurningPoint(4, 3, 4, -1, 0)],
        [],
    )
    assert review.review("4343434", for_retry=True) == ([review.TurningPoint(3, 4, 6, 0, 1)], [])


@pytest.mark.parametrize("code", ["", "0", "８", "12 3", "1111111", "12121214", "4" * 43])
def test_invalid_games_are_rejected_before_solving(code):
    with pytest.raises(ValueError):
        review.review(code)


@pytest.mark.parametrize("seconds", ["nan", "inf", "0", "-1", "11"])
def test_limits(seconds):
    with pytest.raises(SystemExit) as exc:
        review.main(["4", "--seconds", seconds])
    assert exc.value.code == 2


def test_missing_book_ties_and_timeouts(monkeypatch, capsys):
    monkeypatch.setattr(review, "default_book", lambda: None)

    def analyze(self, position, *, weak, time_budget):
        assert weak and time_budget == 0.3
        if position.moves == 0:
            raise PerfectSearchTimeoutError("timeout")
        # A tie for best should not be highlighted, even for a non-preferred move.
        if position.moves == 1:
            return {3: 0, 0: 0}
        return {3: 0, 2: -1}

    monkeypatch.setattr(PerfectSolver, "analyze", analyze)
    assert review.main(["41", "--seconds", "0.3"]) == 0
    output = capsys.readouterr().out
    assert "No proven drop" in output and "Retry" not in output and "Every move" not in output
    assert review.main(["413", "--seconds", "0.3"]) == 0
    output = capsys.readouterr().out
    assert "Unresolved turns (time limit): 1" in output
    assert "First" not in output and "earlier turn is unresolved" in output
    assert "On move 3, X played column 3 (loss). Try 4 for a draw." in output


def test_known_root_with_unresolved_child_does_not_prove_a_mistake(monkeypatch):
    book = OpeningBook.from_entries({0: (3, 1)}, max_ply=0)
    monkeypatch.setattr(review, "default_book", lambda: book)

    def timeout(self, position, *, weak, time_budget):
        assert position == BitPosition.from_moves([0]) and weak and time_budget == 0.1
        raise PerfectSearchTimeoutError

    monkeypatch.setattr(PerfectSolver, "solve", timeout)
    assert review.review("1") == ([], [1])


def test_cancellation_stops_before_solving_another_move(monkeypatch):
    cancel = Event()
    monkeypatch.setattr(review, "default_book", lambda: None)

    def stop(self, position, **kwargs):
        assert position.moves == 0
        cancel.set()
        return {3: 1}

    monkeypatch.setattr(PerfectSolver, "analyze", stop)
    with pytest.raises(CancelledError):
        review.review("4433221", cancel=cancel)


def test_obvious_counterwin_is_proven_even_without_the_book():
    position = BitPosition.from_moves([0, 1] * 3)
    point = review._compare(position, 6, position.played(6), None, PerfectSolver(), 1)
    assert point == review.TurningPoint(7, 7, 1, -1, 1)
    assert review.review("12121272")[0][-1] == point


def test_exact_endgame_in_a_draw_includes_a_missed_block_but_no_distance_penalties():
    code = "722627127512754175665425161517446446333333"
    moves, positions = review._replay(code)
    assert review.replay_code(moves) == code
    assert positions[-1].is_full and not positions[-1].previous_player_won
    solver = PerfectSolver()

    def compare(turn):
        return review._compare(
            positions[turn - 1], moves[turn - 1], positions[turn], None, solver, 1
        )

    # X loses regardless of the delay on 31. O has both a fast and a slow win on 32.
    assert set(solver.analyze(positions[30]).values()) == {-6, -1}
    assert compare(31) is None
    assert set(solver.analyze(positions[31]).values()) == {1, 5, 6}
    assert compare(32) is None
    assert compare(34) == review.TurningPoint(34, 4, 3, 0, 1)
    assert compare(35) == review.TurningPoint(35, 4, 3, -1, 0)
    assert compare(36) == review.TurningPoint(36, 6, 3, 0, 1)
    assert all(compare(turn) is None for turn in range(37, 43))
