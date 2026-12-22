"""Camera-controller regressions with fake frames, no windows or devices."""

from __future__ import annotations

import logging
from unittest.mock import Mock

import numpy as np
import pytest

from pefforza.cli import play_physical
from pefforza.constants import ROWS
from pefforza.rules import empty_board, next_open_row, swap_perspective
from pefforza.vision import diagnose


def _board(moves):
    board = empty_board()
    for index, col in enumerate(moves):
        board[next_open_row(board, col), col] = 1 + index % 2
    return board


class CameraWorker:
    def __init__(self):
        self.requests = []
        self.busy = False
        self.error = None
        self.active_difficulty = "hard"
        self.delay = 0
        self.closed = False

    def request(self, board, player):
        if self.busy:
            return
        self.requests.append((board.copy(), player))
        self.busy = True

    def poll(self):
        if not self.busy:
            return None
        if self.delay:
            self.delay -= 1
            return None
        self.busy = False
        return 2

    def cancel(self):
        self.busy = False

    def close(self):
        self.closed = True
        self.cancel()


def _camera_harness(monkeypatch, module, boards, *, opened=True):
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    camera = Mock()
    camera.isOpened.return_value = opened
    camera.read.side_effect = [(True, frame.copy()) for _ in boards] + [(False, None)]
    detector = Mock()
    detector.matrix = None
    detector.calibrate.return_value = True
    detector.physical_col.side_effect = lambda col: col
    detector.process_frame.side_effect = [(board, frame.copy()) for board in boards]
    monkeypatch.setattr(module, "BoardDetector", lambda: detector)
    monkeypatch.setattr(module.cv2, "VideoCapture", lambda _: camera)
    monkeypatch.setattr(module.cv2, "imshow", Mock())
    monkeypatch.setattr(module.cv2, "destroyAllWindows", Mock())
    monkeypatch.setattr(module.cv2, "waitKey", lambda _: ord(" "))
    monkeypatch.setattr(module.cv2, "putText", Mock())
    if module is play_physical:
        detector.worker = CameraWorker()
        monkeypatch.setattr(module, "OpponentWorker", lambda *a, **kw: detector.worker)
    return camera, detector


@pytest.mark.parametrize("module", [play_physical, diagnose])
def test_camera_open_failure_releases_resources(monkeypatch, module):
    camera, _ = _camera_harness(monkeypatch, module, [], opened=False)
    assert module.main([]) == 2
    camera.release.assert_called_once()


@pytest.mark.parametrize("missing", [False, True])
def test_physical_bad_read_clears_stale_arrow(monkeypatch, missing):
    good = _board([3])
    bad = good.copy()
    bad[0, 0] = 2
    _, detector = _camera_harness(monkeypatch, play_physical, [good, None if missing else bad])
    assert play_physical.main(["--ai-color", "yellow"]) == 0
    assert len(detector.worker.requests) == 1
    detector.draw_move.assert_called_once()
    assert play_physical.cv2.imshow.call_count == 2


def test_physical_draw_announced_instead_of_waiting_for_opponent(monkeypatch, capsys):
    drawn = np.array(
        [[1, 1, 2, 2, 1, 1, 2], [2, 2, 1, 1, 2, 2, 1]] * (ROWS // 2),
        dtype=np.int8,
    )
    _, detector = _camera_harness(monkeypatch, play_physical, [drawn])
    assert play_physical.main(["--ai-color", "yellow"]) == 0
    assert not detector.worker.requests
    output = capsys.readouterr().out
    assert "DRAW" in output
    assert "Opponent's turn" not in output


@pytest.mark.parametrize("cancel_key", ["r", "q", " "])
def test_physical_pending_search_is_discarded_on_resync_quit_or_bad_read(monkeypatch, cancel_key):
    good = _board([3])
    bad = good.copy()
    bad[0, 0] = 2
    camera, detector = _camera_harness(monkeypatch, play_physical, [good, bad, bad])
    detector.worker.delay = 1
    keys = iter([ord(" "), ord(cancel_key), ord("q")])
    monkeypatch.setattr(play_physical.cv2, "waitKey", lambda _: next(keys))
    assert play_physical.main(["--ai-color", "yellow"]) == 0
    assert len(detector.worker.requests) == 1
    detector.draw_move.assert_not_called()
    assert detector.worker.closed
    camera.release.assert_called_once()


@pytest.mark.parametrize("color,moves,player", [("yellow", [3], 2), ("red", [3, 4], 1)])
def test_physical_search_keeps_frames_flowing_and_uses_agent_perspective(
    monkeypatch, color, moves, player
):
    board = _board(moves)
    _, detector = _camera_harness(monkeypatch, play_physical, [board] * 4)
    detector.worker.delay = 2
    keys = iter([ord(" "), 0, 0, ord("q")])
    monkeypatch.setattr(play_physical.cv2, "waitKey", lambda _: next(keys))
    assert play_physical.main(["--ai-color", color]) == 0
    assert len(detector.worker.requests) == 1
    snapshot, perspective = detector.worker.requests[0]
    np.testing.assert_array_equal(snapshot, swap_perspective(board) if player == 2 else board)
    assert perspective == 1
    assert play_physical.cv2.imshow.call_count == 3
    detector.draw_move.assert_called_once()
    assert detector.worker.closed


def test_physical_disconnect_closes_pending_worker(monkeypatch):
    camera, detector = _camera_harness(monkeypatch, play_physical, [_board([3])])
    detector.worker.delay = 100
    assert play_physical.main(["--ai-color", "yellow"]) == 0
    assert detector.worker.closed
    detector.draw_move.assert_not_called()
    camera.release.assert_called_once()


@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("observation", ["new_turn", "human_turn", "winner", "draw", "missing"])
def test_new_camera_analysis_invalidates_pending_and_visible_recommendations(
    monkeypatch, pending, observation
):
    old_moves = [0, 6, 0, 6, 0] if observation == "winner" else [3]
    boards = {
        "new_turn": _board([3, 2, 4]),
        "human_turn": _board([3, 2]),
        "winner": _board([*old_moves, 5, 0]),
        "draw": np.array(
            [[1, 1, 2, 2, 1, 1, 2], [2, 2, 1, 1, 2, 2, 1]] * (ROWS // 2), dtype=np.int8
        ),
        "missing": None,
    }
    old_board = _board(old_moves)
    if observation == "draw":
        old_board = boards[observation].copy()
        old_board[0, 2] = 0
    _, detector = _camera_harness(monkeypatch, play_physical, [old_board, boards[observation]])
    detector.worker.delay = int(pending)
    drawn_frames = []
    monkeypatch.setattr(
        play_physical.cv2,
        "imshow",
        lambda *args: drawn_frames.append(detector.draw_move.call_count),
    )
    assert play_physical.main(["--ai-color", "yellow"]) == 0
    assert len(detector.worker.requests) == (2 if observation == "new_turn" else 1)
    first = 0 if pending else 1
    assert drawn_frames == [first, first + (observation == "new_turn")]
    assert detector.worker.closed


@pytest.mark.parametrize("save_result", [True, False, "exception"])
def test_diagnose_only_reports_successful_saves(monkeypatch, caplog, save_result):
    caplog.set_level(logging.INFO)
    board = empty_board()
    camera, detector = _camera_harness(monkeypatch, diagnose, [board, board.copy()])
    detector.width = 100
    detector.height = 100
    detector.cell_confidences.return_value = np.zeros_like(board, dtype=np.float32)
    keys = iter([ord("s"), ord("q")])
    monkeypatch.setattr(diagnose.cv2, "waitKey", lambda _: next(keys))
    save = Mock(return_value=save_result)
    if save_result == "exception":
        save.side_effect = diagnose.cv2.error("encoder unavailable")
    monkeypatch.setattr(diagnose.cv2, "imwrite", save)

    assert diagnose.main([]) == 0
    save.assert_called_once()
    assert save.call_args.args[0] == "vision_debug.png"
    camera.release.assert_called_once()
    if save_result is True:
        assert "Saved warped board" in caplog.text
        assert "Could not save" not in caplog.text
    else:
        assert "Saved warped board" not in caplog.text
        assert "Could not save" in caplog.text
        assert "vision_debug.png" in caplog.text
