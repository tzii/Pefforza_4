"""End-to-end tests of the terminal and Pygame game loops.

Human input is scripted (``input()`` for the CLI, a fake ``pygame.event.get``
for the GUI) and Pygame runs on SDL's dummy video driver, so no terminal,
window, audio device, or trained model is needed.
"""

from __future__ import annotations

import builtins
import itertools
import logging
import os
import time

import numpy as np
import pytest

from pefforza.constants import COLS, ROWS


def _scripted_input(monkeypatch, answers):
    it = iter(answers)

    def fake_input(prompt: str = "") -> str:
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr(builtins, "input", fake_input)


# ---------------------------------------------------------------- play_cli
@pytest.mark.parametrize("difficulty", ["easy", "medium", "hard"])
def test_cli_full_game_terminates(monkeypatch, capsys, difficulty):
    from pefforza.cli import play_cli

    monkeypatch.setenv("PEFFORZA_TTS_BACKEND", "null")
    # Garbage, out-of-range, then every column forever: exercises the
    # validation branches and guarantees the game reaches an end state.
    _scripted_input(monkeypatch, itertools.chain(["abc", "9"], itertools.cycle("1234567")))
    rc = play_cli.main(["--difficulty", difficulty, "--seed", "0", "--voice"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Please enter a number." in out
    assert "between 1 and 7" in out
    assert "wins." in out or "draw" in out


def test_cli_reports_full_column(monkeypatch, capsys):
    from pefforza.cli import play_cli

    valid = [c for c in range(COLS) if c != 0]
    _scripted_input(monkeypatch, ["1", "2"])
    assert play_cli.get_human_action(valid) == 1
    assert "column is full" in capsys.readouterr().out


def test_cli_eof_is_a_clean_interrupt(monkeypatch):
    from pefforza.cli import play_cli

    _scripted_input(monkeypatch, [])
    assert play_cli.main(["--difficulty", "easy", "--seed", "0"]) == 130


def test_cli_retry_restores_history_and_records_only_accepted_moves(monkeypatch, capsys):
    from pefforza.cli import play_cli

    _scripted_input(monkeypatch, ["0", "bad", "1"])
    assert play_cli.main(["--position", "443322"]) == 0
    out = capsys.readouterr().out
    assert "AI is thinking" not in out
    assert "Human wins." in out
    assert out.count("pefforza-review 4433221") == 1


def test_cli_rejects_an_ai_turn_before_starting_the_game(capsys):
    from pefforza.cli import play_cli

    with pytest.raises(SystemExit) as exc:
        play_cli.main(["--position", "4"])
    assert exc.value.code == 2 and "so X can play" in capsys.readouterr().err


def test_print_board_renders_tokens(capsys):
    from pefforza.cli.play_cli import print_board

    board = np.zeros((ROWS, COLS), dtype=np.int8)
    board[ROWS - 1, 0] = 1
    board[ROWS - 1, 1] = 2
    print_board(board)
    assert "| X O" in capsys.readouterr().out


# ---------------------------------------------------------------- play_gui
@pytest.fixture
def headless_gui(monkeypatch, tmp_path):
    """play_gui on SDL's dummy driver; yields ``(pygame, apps)``, apps started so far."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.chdir(tmp_path)  # a triggered watchdog writes watchdog.log to the cwd
    pygame = pytest.importorskip("pygame")
    from pefforza.cli import play_gui

    apps = []

    class RecordedApp(play_gui.GameApp):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            apps.append(self)

    monkeypatch.setattr(play_gui, "GameApp", RecordedApp)
    yield pygame, apps
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler, logging.FileHandler):
            root.removeHandler(handler)
            handler.close()


@pytest.mark.parametrize("animate", [False, True])
def test_gui_full_game_stays_open_until_the_player_leaves(headless_gui, monkeypatch, animate):
    """A whole game through main(): real event loop, renderer and AI process."""
    pygame, apps = headless_gui
    from pefforza.cli import play_gui

    keys = itertools.cycle(range(pygame.K_1, pygame.K_7 + 1))
    results = []
    deadline = time.monotonic() + 60

    def fake_get(*_args, **_kwargs):
        assert time.monotonic() < deadline, "the game never finished"
        app = apps[0]
        if app.session.game_over:
            # The result must survive further frames: no timer closes the window.
            results.append(app.session.status)
            if len(results) > 5:
                return [pygame.event.Event(pygame.QUIT)]
            return []
        return [pygame.event.Event(pygame.KEYDOWN, key=next(keys))]

    monkeypatch.setattr(pygame.event, "get", fake_get)
    argv = ["--difficulty", "medium", "--seed", "0"]
    if not animate:
        argv.append("--no-animate")
    assert play_gui.main(argv) == 0
    assert len(set(results)) == 1
    assert apps[0].worker.error is None
    assert not os.path.exists("watchdog.log")  # medium always blocks


def test_gui_quit_event_exits(headless_gui, monkeypatch):
    pygame, apps = headless_gui
    from pefforza.cli import play_gui

    monkeypatch.setattr(pygame.event, "get", lambda: [pygame.event.Event(pygame.QUIT)])
    assert play_gui.main(["--difficulty", "easy", "--lessons"]) == 0
    assert apps[0].lesson_index == 0
    assert not apps[0].session.game_over


def test_gui_replays_review_position_and_accepts_a_different_move(headless_gui, monkeypatch):
    pygame, apps = headless_gui
    from pefforza.cli import play_gui

    def choose_winning_column():
        game = apps[0].session
        if game.game_over:
            return [pygame.event.Event(pygame.QUIT)]
        assert game.moves == [3, 3, 2, 2, 1, 1] and game.current_player == 1
        return [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_1)]

    monkeypatch.setattr(pygame.event, "get", choose_winning_column)
    assert play_gui.main(["--position", "443322", "--no-animate"]) == 0
    assert apps[0].session.winner == 1
    assert apps[0].session.undo()
    assert apps[0].session.moves == [3, 3, 2, 2, 1, 1]


@pytest.mark.parametrize(
    "code", ["4", "447x", "12121272", "11111112", "722627127512754175665425161517446446333333"]
)
def test_gui_rejects_bad_practice_positions_before_opening_a_window(headless_gui, code):
    from pefforza.cli import play_gui

    with pytest.raises(SystemExit) as exc:
        play_gui.main(["--position", code])
    assert exc.value.code == 2 and not headless_gui[1]


def test_gui_reports_an_ignored_threat(headless_gui, monkeypatch):
    """The watchdog still runs on the moves of the worker process."""
    pygame, apps = headless_gui
    from pefforza.cli import play_gui

    class IgnoresThreats:
        active_difficulty = "easy"
        error = None
        busy = False

        def __init__(self, *_args, **_kwargs):
            self.replies = iter((6, 6, 5))

        def request(self, _board, _player):
            self.busy = True

        def poll(self):
            self.busy = False
            return next(self.replies)

        def cancel(self):
            self.busy = False

        close = cancel

    monkeypatch.setattr(play_gui, "OpponentWorker", IgnoresThreats)
    keys = iter((pygame.K_1, pygame.K_2, pygame.K_3))
    frames = itertools.count()

    def fake_get(*_args, **_kwargs):
        if next(frames) > 20:
            return [pygame.event.Event(pygame.QUIT)]
        key = next(keys, None)
        return [] if key is None else [pygame.event.Event(pygame.KEYDOWN, key=key)]

    monkeypatch.setattr(pygame.event, "get", fake_get)
    assert play_gui.main(["--no-animate"]) == 0
    assert "Watchdog" in apps[0].notice
    with open("watchdog.log", encoding="utf-8") as log:
        assert "Human could win at column 3, AI played 5" in log.read()


def test_watchdog_flags_an_ignored_block():
    from pefforza.cli.play_gui import watchdog_diagnostic

    board = np.zeros((ROWS, COLS), dtype=np.int8)
    board[ROWS - 1, 0:3] = 1  # human threatens column 3
    board[ROWS - 2, 0:2] = 2
    message = watchdog_diagnostic(board, 6, "easy")
    assert message is not None
    assert "Human could win at column 3, AI played 6" in message
    assert watchdog_diagnostic(board, 3, "easy") is None


def test_watchdog_accepts_taking_own_win_over_blocking():
    from pefforza.cli.play_gui import watchdog_diagnostic

    board = np.zeros((ROWS, COLS), dtype=np.int8)
    board[ROWS - 1, 0:3] = 1  # human threatens column 3
    board[ROWS - 1, 4] = 1
    for r in range(ROWS - 3, ROWS):
        board[r, 6] = 2  # AI threatens vertically in column 6
    assert watchdog_diagnostic(board, 6, "easy") is None
    assert watchdog_diagnostic(board, 5, "easy") is not None


def _env_board(sequence: str) -> np.ndarray:
    """Env view (1 = human, moving first; 2 = AI) from one-based columns."""
    from pefforza.rules import next_open_row

    board = np.zeros((ROWS, COLS), dtype=np.int8)
    for i, c in enumerate(sequence):
        board[next_open_row(board, int(c) - 1), int(c) - 1] = 1 if i % 2 == 0 else 2
    return board


def test_watchdog_accepts_any_of_several_own_wins():
    """Review finding: with two AI wins, the second one was flagged."""
    from pefforza.agent.minimax import find_immediate_win
    from pefforza.cli.play_gui import watchdog_diagnostic

    board = _env_board("4474452525534622435")  # AI to move; wins at 2 and 5
    valid = [c for c in range(COLS) if board[0, c] == 0]
    assert find_immediate_win(board, 1, valid) is not None  # the human threatens
    assert watchdog_diagnostic(board, 2, "easy") is None
    assert watchdog_diagnostic(board, 5, "easy") is None


def test_watchdog_accepts_blocking_either_half_of_a_double_threat():
    from pefforza.cli.play_gui import watchdog_diagnostic

    board = np.zeros((ROWS, COLS), dtype=np.int8)
    board[ROWS - 1, 1:4] = 1  # human wins at column 0 or 4
    board[ROWS - 2, 1:3] = 2
    assert watchdog_diagnostic(board, 0, "easy") is None
    assert watchdog_diagnostic(board, 4, "easy") is None
    assert watchdog_diagnostic(board, 6, "easy") is not None


def test_no_watchdog_without_a_threat():
    from pefforza.cli.play_gui import watchdog_diagnostic

    board = np.zeros((ROWS, COLS), dtype=np.int8)
    assert watchdog_diagnostic(board, 0, "easy") is None
