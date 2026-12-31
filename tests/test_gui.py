"""Native GUI behavior, without a real screen, audio device, or trained model."""

from __future__ import annotations

from concurrent.futures import wait
from threading import Event

import numpy as np
import pygame
import pytest

from pefforza.cli import play_gui, review
from pefforza.cli.gui_view import (
    BOARD_X,
    BOARD_Y,
    HEIGHT,
    RED,
    WIDTH,
    GameView,
    buttons_for,
    cell_center,
    column_at,
    map_pointer,
    viewport,
)
from pefforza.cli.lessons import LESSONS
from pefforza.constants import ROWS
from scripts.preview_gui import parse_event, snapshot


class FakeWorker:
    def __init__(self, *args, **kwargs):
        self.active_difficulty = args[0] if args else "hard"
        self.busy = False
        self.error = None
        self.result = None
        self.requests = 0
        self.closed = False

    def request(self, board, player):
        self.busy = True
        self.requests += 1

    def poll(self):
        result = self.result
        if result is not None:
            self.result = None
            self.busy = False
        return result

    def cancel(self):
        self.busy = False
        self.result = None

    def close(self):
        self.closed = True
        self.cancel()


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(play_gui, "OpponentWorker", FakeWorker)
    instance = play_gui.GameApp(animate=False)
    yield instance
    instance.close()


def key(app, value, now=0):
    app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=value), now)


def test_keyboard_and_ai_turn_ignore_duplicate_input(app):
    key(app, pygame.K_4)
    key(app, pygame.K_5)
    assert app.session.moves == [3]
    app.tick(0)
    app.tick(1)
    assert app.worker.requests == 1
    app.worker.result = 2
    app.tick(2)
    assert app.session.moves == [3, 2]
    assert app.session.current_player == 1


def test_arrows_enter_and_space_use_selected_column(app):
    key(app, pygame.K_RIGHT)
    key(app, pygame.K_RETURN)
    assert app.session.moves == [4]
    key(app, pygame.K_r)
    key(app, pygame.K_LEFT)
    key(app, pygame.K_SPACE)
    assert app.session.moves == [3]


def test_restart_during_search_discards_the_pending_result(app):
    key(app, pygame.K_4)
    app.tick(0)
    app.worker.result = 2
    key(app, pygame.K_r)
    app.tick(10)
    assert app.session.moves == []
    assert not app.worker.busy


def test_undo_during_search_and_after_ai_reply(app):
    key(app, pygame.K_4)
    app.tick(0)
    key(app, pygame.K_u)
    assert app.session.moves == []
    key(app, pygame.K_2)
    app.tick(10)
    app.worker.result = 5
    app.tick(20)
    key(app, pygame.K_u)
    assert app.session.moves == []
    assert app.session.current_player == 1


def test_animation_is_nonblocking_and_can_be_cancelled_without_undoing_old_moves(app):
    app.session.play(3)
    app.session.play(2)
    app.animate = True
    key(app, pygame.K_5, now=100)
    app.tick(101)
    assert app.animation is not None
    assert app.session.moves == [3, 2]
    key(app, pygame.K_u, now=102)
    app.tick(1000)
    assert app.animation is None
    assert app.session.moves == [3, 2]
    assert app.worker.requests == 0


def test_animation_commits_exactly_one_drop(app):
    app.animate = True
    key(app, pygame.K_4, now=100)
    key(app, pygame.K_4, now=101)
    app.tick(100 + app.animation_duration)
    assert app.session.moves == [3]
    assert app.worker.requests == 1


def test_hint_and_full_column_preserve_board(app):
    key(app, pygame.K_h)
    assert app.hint_col == 3
    assert "center" in app.session.status
    assert not app.session.board.any()
    for _ in range(ROWS):
        app.session.play(0)
    board = app.session.board.copy()
    key(app, pygame.K_1)
    assert "full" in app.notice
    np.testing.assert_array_equal(app.session.board, board)
    assert not app.session.game_over


def test_hint_and_keyboard_drop_always_share_the_highlighted_column(app):
    app.selected_col = 0
    key(app, pygame.K_h)
    assert app.hint_col == app.selected_col == 3
    key(app, pygame.K_RIGHT)
    assert app.hint_col is None
    assert app.selected_col == 4
    key(app, pygame.K_RETURN)
    assert app.session.moves == [4]


def test_pointer_selection_clears_the_old_hint_highlight(app):
    key(app, pygame.K_h)
    app.handle_event(pygame.event.Event(pygame.MOUSEMOTION, pos=cell_center(0, 5)), 0)
    assert app.hint_col is None
    assert app.selected_col == 5


def test_results_stay_visible_until_player_chooses_replay(app):
    for col in [0, 6, 1, 6, 2, 5, 3]:
        app.session.play(col)
    app.tick(100_000)
    key(app, pygame.K_5)
    assert app.running
    assert app.session.winner == 1
    assert len(app.session.moves) == 7
    key(app, pygame.K_r)
    assert not app.session.game_over


def _finish_game(app, code):
    for digit in code:
        app.commit_drop(int(digit) - 1)
    assert app.session.game_over
    assert app._pending_review is not None
    assert not wait([app._pending_review], timeout=10).not_done
    app.tick(0)


@pytest.mark.parametrize("click", [False, True])
def test_retry_restores_exact_turn_and_continues_normal_play(app, capsys, click):
    _finish_game(app, "4433221")
    assert app.turning_point == review.TurningPoint(3, 3, 4, -1, 1)
    assert app.session.winner == 1 and app.session.winning_cells
    assert "Try 4 for a win" in app.review_status
    app.tick(10)
    assert capsys.readouterr().out.count("pefforza-review 4433221") == 1
    app.selected_col = app.hint_col = 0
    app.notice = "old notice"
    if click:
        pos = buttons_for(app)["retry"].center
        app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=pos, button=1), 0)
    else:
        key(app, pygame.K_t)
    game = app.session
    assert game.moves == [3, 3] and game.current_player == 1
    assert not game.game_over and not game.winner and not game.winning_cells
    assert game.board.sum() == 3 and game.board[-2:, 3].tolist() == [2, 1]
    assert app.turning_point is None and not app.review_status and not app.notice
    assert app.animation is None and app.hint_col is None and app.worker.requests == 0
    assert "retry" not in buttons_for(app)
    key(app, pygame.K_h)
    assert app.hint_col is not None
    key(app, pygame.K_4)
    app.tick(20)
    assert game.moves == [3, 3, 3] and app.worker.requests == 1
    app.worker.result = 3
    app.tick(30)
    assert game.moves == [3, 3, 3, 3]
    key(app, pygame.K_u)
    assert game.moves == [3, 3]
    key(app, pygame.K_r)
    assert game.moves == [] and not game.board.any()


def test_no_retry_for_optimal_game_or_unproved_moves(app, monkeypatch):
    _finish_game(app, "4141414")
    assert app.turning_point is None and "best possible" in app.review_status
    assert "retry" not in buttons_for(app)
    key(app, pygame.K_t)
    assert app.session.game_over
    key(app, pygame.K_r)
    monkeypatch.setattr(play_gui, "review", lambda *a, **kw: review.Review([], [1, 3]))
    _finish_game(app, "4433221")
    assert app.turning_point is None and app.unresolved == [1, 3]
    assert "No proven mistake" in app.review_status and "retry" not in buttons_for(app)
    key(app, pygame.K_t)
    assert app.session.game_over


def test_retry_after_timeouts_restores_the_later_proven_decision(app, monkeypatch, capsys):
    def timeout(*args, **kwargs):
        raise review.PerfectSearchTimeoutError

    monkeypatch.setattr(review, "default_book", lambda: None)
    monkeypatch.setattr(review.PerfectSolver, "analyze", timeout)
    _finish_game(app, "12121272")
    assert app.session.winner == 2 and app.unresolved == [1, 3, 5]
    assert "first" not in app.review_status.lower() and app.turning_point.turn == 7
    key(app, pygame.K_t)
    assert app.session.moves == [0, 1] * 3 and not app.unresolved
    key(app, pygame.K_1)
    assert app.session.winner == 1
    assert capsys.readouterr().out.splitlines() == [
        "Review this game with pefforza-review 12121272",
        "Review this game with pefforza-review 1212121",
    ]


def test_review_failure_leaves_the_result_playable(app, monkeypatch):
    def failed(*args, **kwargs):
        raise RuntimeError("solver unavailable")

    monkeypatch.setattr(play_gui, "review", failed)
    _finish_game(app, "4433221")
    assert "unavailable" in app.review_status and app.turning_point is None
    key(app, pygame.K_u)
    assert not app.session.game_over and not app.review_status


@pytest.mark.parametrize("command", ["restart", "undo", "difficulty", "lessons", "close"])
def test_board_change_discards_running_review_even_if_it_returns_a_result(
    app, monkeypatch, command
):
    started = Event()

    def delayed(code, *, for_retry, cancel):
        assert code == "4433221" and for_retry
        started.set()
        assert cancel.wait(5)
        return review.Review([review.TurningPoint(3, 3, 4, -1, 1)], [])

    monkeypatch.setattr(play_gui, "review", delayed)
    for digit in "4433221":
        app.commit_drop(int(digit) - 1)
    future = app._pending_review
    assert started.wait(5)
    app.tick(0)
    key(app, pygame.K_t)
    assert app.session.game_over and "Checking" in app.review_status
    if command == "close":
        app.close()
    else:
        app.command(command)
    assert future.result(timeout=5).human_mistake
    app.tick(1)
    assert app._pending_review is None and not app.review_status and not app.turning_point
    assert "retry" not in buttons_for(app)


def test_draw_code_wraps_and_retry_can_return_to_move_one(app, capsys, monkeypatch):
    code = "722627127512754175665425161517446446333333"
    _finish_game(app, code)
    assert not app.session.winner and app.turning_point.turn == 1
    assert f"pefforza-review {code}" in capsys.readouterr().out
    pygame.font.init()
    try:
        view = GameView()
        lines = []
        monkeypatch.setattr(view, "text", lambda screen, text, *args: lines.append(text))
        view.draw(pygame.Surface((WIDTH, HEIGHT)), app, 0)
        assert code[:21] in lines and code[21:] in lines and "Try this turn again" in lines
    finally:
        pygame.font.quit()
    key(app, pygame.K_t)
    assert app.session.moves == [] and app.session.current_player == 1
    assert not app.session.game_over


def test_difficulty_change_stops_old_worker_and_starts_a_fresh_round(app):
    old_worker = app.worker
    key(app, pygame.K_4)
    key(app, pygame.K_d)
    assert old_worker.closed
    assert app.difficulty == "impossible"
    assert not app.session.moves


@pytest.mark.parametrize("event", [pygame.QUIT, pygame.KEYDOWN])
def test_quit_never_waits_for_a_move(app, event):
    key(app, pygame.K_4)
    app.handle_event(pygame.event.Event(event, key=pygame.K_ESCAPE), 0)
    app.tick(0)
    assert not app.running
    assert app.worker.requests == 0


def test_pointer_hit_targets_and_letterboxing(app):
    assert column_at((BOARD_X - 1, BOARD_Y)) is None
    assert column_at(cell_center(0, 6)) == 6
    area = viewport((WIDTH // 2, HEIGHT // 2 + 100))
    assert area.y == 50
    x, y = cell_center(0, 4)
    event = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(x // 2, y // 2 + 50), button=1)
    mapped = map_pointer(event, area)
    app.handle_event(mapped, 0)
    assert app.session.moves == [4]
    event.pos = (0, 0)
    assert map_pointer(event, area) is None


def test_right_click_does_not_play(app):
    event = pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=cell_center(0, 3), button=3)
    app.handle_event(event, 0)
    assert not app.session.moves


def test_render_opening_hint_and_finished_game(app):
    pygame.font.init()
    try:
        view = GameView()
        screen = pygame.Surface((WIDTH, HEIGHT))
        view.draw(screen, app, 0)
        key(app, pygame.K_h)
        view.draw(screen, app, 1)
        for col in [0, 6, 1, 6, 2, 5, 3]:
            app.session.play(col)
        view.draw(screen, app, 2)
        x, y = cell_center(ROWS - 1, 0)
        assert screen.get_at((x + 15, y))[:3] == RED
    finally:
        pygame.font.quit()


@pytest.mark.parametrize(
    "payload",
    [
        {"kind": "key", "key": "Escape"},
        {"kind": "click", "x": -1, "y": 0},
        {"kind": "move", "x": WIDTH, "y": 0},
        {"kind": "click", "x": True, "y": 0},
        {"kind": "other"},
    ],
)
def test_preview_rejects_unsupported_input(payload):
    with pytest.raises(ValueError):
        parse_event(payload)


def test_preview_translates_only_game_input():
    event = parse_event({"kind": "key", "key": "4"})
    assert event.type == pygame.KEYDOWN and event.key == pygame.K_4
    event = parse_event({"kind": "click", "x": 80, "y": 240})
    assert event.pos == (80, 240) and event.button == 1


@pytest.mark.parametrize("index", range(len(LESSONS)))
def test_lessons_accept_solution_without_starting_opponent(app, index):
    app.load_lesson(index)
    lesson = LESSONS[index]
    key(app, pygame.K_1 + lesson.answers[0])
    app.tick(1000)
    assert app.lesson_attempted and app.lesson_solved
    assert app.session.status == lesson.explanation
    assert app.worker.requests == 0
    key(app, pygame.K_1)
    assert app.session.moves == [*lesson.moves, lesson.answers[0]]
    key(app, pygame.K_u)
    assert app.session.moves == list(lesson.moves)
    assert not app.lesson_attempted


def test_lesson_retry_hint_next_and_free_play(app):
    key(app, pygame.K_4)
    app.tick(0)
    app.worker.result = 2
    key(app, pygame.K_l)
    assert app.lesson_index == 0 and not app.worker.busy
    key(app, pygame.K_1)
    assert app.lesson_attempted and not app.lesson_solved
    key(app, pygame.K_h)
    assert app.session.status == LESSONS[0].explanation
    key(app, pygame.K_r)
    key(app, pygame.K_h)
    assert app.hint_col == 3
    key(app, pygame.K_n)
    assert app.lesson_index == 1
    key(app, pygame.K_l)
    assert app.lesson_index is None
    assert not app.session.moves
    key(app, pygame.K_4)
    app.tick(1)
    assert app.worker.busy


def test_lesson_animation_can_be_cancelled_and_cannot_start_ai(app):
    app.load_lesson(0)
    app.animate = True
    key(app, pygame.K_4)
    key(app, pygame.K_u)
    app.tick(1000)
    assert app.session.moves == list(LESSONS[0].moves)
    key(app, pygame.K_4, now=1000)
    app.tick(2000)
    assert app.lesson_solved
    assert app.worker.requests == 0


def test_fallback_engine_is_visible_and_reset_clears_it(app):
    app.difficulty = "neural"
    app.worker.active_difficulty = "medium"
    assert app.opponent_label == "Medium (fallback)"
    app.worker.active_difficulty = "fallback"
    assert app.opponent_label == "Legal fallback"


def test_browser_snapshot_keeps_drop_separate_from_committed_board(app):
    app.animate = True
    key(app, pygame.K_4, now=100)
    first = snapshot(app, 125)
    second = snapshot(app, 140)
    assert first["animation"]["id"] == second["animation"]["id"] == 100
    assert first["animation"]["elapsed"] == 25
    assert second["animation"]["elapsed"] == 40
    assert first["animation"]["row"] == ROWS - 1
    assert first["board"] == app.session.board.tolist()
    assert first["moves"] == 0
    key(app, pygame.K_u)
    assert snapshot(app, 150)["animation"] is None
    assert first["animation"] is not None


def test_browser_snapshot_reports_lessons_fallback_and_winning_cells(app):
    app.load_lesson(0)
    key(app, pygame.K_4)
    state = snapshot(app, 0)
    assert state["lessonSolved"] and state["lessonAttempted"]
    assert state["lessonTitle"] == LESSONS[0].title
    assert len(state["winningCells"]) == 4
    state["board"][0][0] = 2
    assert app.session.board[0, 0] == 0
    app.difficulty = "neural"
    app.worker.active_difficulty = "medium"
    assert snapshot(app, 0)["difficulty"] == "Medium (fallback)"


@pytest.mark.parametrize("column", [-1, 7, True, 1.5, "3", None])
def test_preview_rejects_invalid_column_selection(column):
    with pytest.raises(ValueError):
        parse_event({"kind": "select", "column": column})


def test_preview_column_selection_uses_desktop_geometry(app):
    app.handle_event(parse_event({"kind": "select", "column": 5}), 0)
    assert app.selected_col == 5
    assert not app.session.moves
