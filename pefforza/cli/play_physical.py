"""Physical-board assistant: read a real board through the webcam.

Two capture modes share one analysis path:

* default (on demand): press SPACE to capture the current board state, run
  the chosen AI opponent, and overlay the recommended column;
* ``--watch``: the board is read every frame, and a reading is analyzed
  only once it has been identical for ``--stable-frames`` consecutive frames
  (hands and falling tokens never reach the AI). New recommendations are
  announced once, by voice when ``--voice`` is on.

The AI searches in a separate process, so the camera picture keeps moving
while it thinks. A result that no longer matches the analyzed board (new
reading, reset, quit) is dropped, never drawn.

Calibration locates the board automatically (press ENTER to accept the
outline, or click the 4 corners), and every validated reading re-fits the
color thresholds to the current lighting. Press 'r' to reset board tracking
and 'q' to quit.

Difficulty tiers (same as ``play_gui.py``):
  easy        Random opponent.
  medium      1-ply heuristic (win/block/center).
  hard        Opening book, then bitboard search, depth 8. Default.
  impossible  Exact opening book, then the exact solver (~3s budget);
              tactically-safe fallback when a proof does not fit the budget.
  neural      CNN distilled from exact solver labels; no search.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from pefforza.agent.difficulty import (
    DEFAULT_DIFFICULTY,
    DIFFICULTY_NAMES,
    describe_difficulties,
)
from pefforza.agent.evaluate import Agent
from pefforza.cli.gui_game import OpponentWorker
from pefforza.constants import DEFAULT_MODEL_PATH
from pefforza.rules import (
    Board,
    available_columns,
    check_winner,
    player_to_move,
    swap_perspective,
)
from pefforza.vision.board_detector import BoardDetector
from pefforza.vision.validation import BoardStateValidator

logger = logging.getLogger(__name__)

Grid = Board
AnalysisKind = Literal["rejected", "resynced", "game_over", "wait", "think", "move"]

DEFAULT_STABLE_FRAMES = 8
DEFAULT_RELOCALIZE_INTERVAL = 15


@dataclass(frozen=True)
class Analysis:
    """Outcome of analyzing one board reading.

    ``display_col`` is set only for ``kind == "move"`` and is expressed in
    the coordinate system of the grid that was analyzed (the mirrored display
    frame); translate it with :meth:`BoardDetector.physical_col` before
    telling a human which physical column to play.
    """

    kind: AnalysisKind
    message: str
    display_col: int | None = None
    winner: int = 0
    # Only for ``kind == "think"``: the board as the agent sees it (1 = self).
    agent_view: Grid | None = field(default=None, compare=False, repr=False)


class PhysicalAssistant:
    """Turn validated board readings (vision view: 1 = red, 2 = yellow) into advice.

    Pure logic - no camera, window, or audio - so the whole decision path is
    unit-testable with synthetic grids. :meth:`assess` decides what a reading
    means without searching; :meth:`analyze` also asks ``agent`` for the move.
    """

    def __init__(
        self,
        agent: Agent | None = None,
        *,
        ai_is_red: bool,
        validator: BoardStateValidator | None = None,
    ) -> None:
        self.agent = agent
        self.ai_is_red = ai_is_red
        self.validator = validator if validator is not None else BoardStateValidator()

    @property
    def ai_token(self) -> int:
        return 1 if self.ai_is_red else 2

    def reset(self) -> None:
        self.validator.reset()

    def assess(self, grid: Grid) -> Analysis:
        """Validate a reading; ``kind == "think"`` means the AI is to move."""
        check = self.validator.accept(grid)
        if not check.ok:
            # A misread (hand occlusion, mid-drop token, glare) must never
            # reach the AI as a real position.
            return Analysis("rejected", f"Board rejected: {check.reason}.")
        # Informational accept, e.g. a new game after the board was cleared.
        # The position is still analyzed: in watch mode the same reading is
        # not analyzed twice, so an AI that opens the new game must get its
        # move from this reading.
        resync = None if check.reason is None else f"Board accepted: {check.reason}."

        winner = check_winner(grid)
        if winner != 0:
            name = "RED" if winner == 1 else "YELLOW"
            return Analysis("game_over", f"{name} WINS!", winner=winner)
        if not available_columns(grid):
            # Before the turn check: on a full board nobody is to move.
            return Analysis("game_over", "DRAW - the board is full.")

        # The validator already proved the counts are turn-compatible.
        if player_to_move(grid) != self.ai_token:
            if resync is not None:
                return Analysis("resynced", resync)
            return Analysis("wait", "Opponent's turn - waiting for their move.")

        # Agents always see themselves as player 1.
        agent_view = grid.copy() if self.ai_is_red else swap_perspective(grid)
        thinking = "AI is thinking..." if resync is None else f"{resync} AI is thinking..."
        return Analysis("think", thinking, agent_view=agent_view)

    def analyze(self, grid: Grid) -> Analysis:
        """:meth:`assess`, then ask the agent for the move if it is its turn."""
        result = self.assess(grid)
        if result.kind != "think" or result.agent_view is None:
            return result
        if self.agent is None:
            raise ValueError("analyze() needs an agent; use assess() without one")
        valid = available_columns(result.agent_view)
        col = int(self.agent(result.agent_view, 1, valid))
        if col not in valid:
            col = valid[0]
        return Analysis("move", result.message.replace("is thinking...", "move ready."), col)


class StableGridFilter:
    """Debounce a stream of per-frame grid readings for ``--watch`` mode.

    :meth:`update` returns a grid only when the same reading has been seen
    for ``frames`` consecutive frames *and* differs from the last grid it
    returned, so each settled board state is analyzed exactly once.
    """

    def __init__(self, frames: int = DEFAULT_STABLE_FRAMES) -> None:
        if frames < 1:
            raise ValueError("frames must be >= 1")
        self.frames = frames
        self._candidate: Grid | None = None
        self._streak = 0
        self._emitted: Grid | None = None

    def reset(self) -> None:
        self._candidate = None
        self._streak = 0
        self._emitted = None

    def update(self, grid: Grid | None) -> Grid | None:
        if grid is None:
            self._candidate = None
            self._streak = 0
            return None
        if self._candidate is not None and np.array_equal(grid, self._candidate):
            self._streak += 1
        else:
            self._candidate = grid.copy()
            self._streak = 1
        if self._streak < self.frames:
            return None
        if self._emitted is not None and np.array_equal(self._candidate, self._emitted):
            return None
        self._emitted = self._candidate.copy()
        return self._emitted.copy()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Physical Connect 4 assistant.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Difficulty tiers:\n" + describe_difficulties(),
    )
    p.add_argument(
        "--difficulty",
        choices=DIFFICULTY_NAMES,
        default=DEFAULT_DIFFICULTY,
        help=f"AI strength (default: {DEFAULT_DIFFICULTY}).",
    )
    p.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Checkpoint used by --difficulty=neural (default: {DEFAULT_MODEL_PATH}).",
    )
    p.add_argument("--camera", type=int, default=0)
    p.add_argument(
        "--ai-color",
        choices=["red", "yellow"],
        default=None,
        help="Skip the interactive prompt by setting the AI color upfront.",
    )
    p.add_argument(
        "--watch",
        action="store_true",
        help="Analyze continuously instead of on SPACE (debounced, see --stable-frames).",
    )
    p.add_argument(
        "--stable-frames",
        type=int,
        default=DEFAULT_STABLE_FRAMES,
        help=(
            "--watch only: identical consecutive readings required before a board "
            f"is analyzed (default: {DEFAULT_STABLE_FRAMES})."
        ),
    )
    p.add_argument(
        "--voice",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Announce recommendations with text-to-speech.",
    )
    p.add_argument(
        "--auto-relocalize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically re-locate the board when the camera or board moves (default: on).",
    )
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)
    if args.stable_frames < 1:
        p.error("--stable-frames must be >= 1")
    return args


def _prompt_ai_color() -> bool:
    print("\nWho should the AI play as?")
    print("  1. Red    (plays first)")
    print("  2. Yellow (plays second)")
    while True:
        choice = input("Enter 1 or 2: ").strip()
        if choice in {"1", "2"}:
            return choice == "1"
        print("Invalid choice.")


def _make_voice(enabled: bool):  # -> VoiceEngine | None
    if not enabled:
        return None
    try:
        from pefforza.interaction.voice import VoiceEngine

        return VoiceEngine()
    except Exception as exc:  # voice is optional and must never stop the game
        logger.warning("Voice disabled: %s", exc)
        return None


def _put_text(frame, text: str, y: int, scale: float, color: tuple[int, int, int], width: int):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, width)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _parse_args(argv)

    cap = cv2.VideoCapture(args.camera)
    voice = None
    # Starts its process on the first request only.
    worker = OpponentWorker(args.difficulty, seed=args.seed, model_path=args.model)
    try:
        if not cap.isOpened():
            logger.error("Could not open webcam at index %d.", args.camera)
            return 2
        voice = _make_voice(args.voice)
        ai_is_red = (args.ai_color == "red") if args.ai_color else _prompt_ai_color()
        ai_color_name = "RED" if ai_is_red else "YELLOW"
        print(f"AI will play as {ai_color_name} at difficulty: {args.difficulty}")

        assistant = PhysicalAssistant(ai_is_red=ai_is_red)
        stable = StableGridFilter(args.stable_frames)
        detector = BoardDetector()

        if voice is not None:
            voice.speak("Please switch to the camera window and calibrate the board.")
        print("\nStarting calibration: the board is located automatically - press ENTER")
        print("once it is outlined, or click its 4 corners (any order). 'q' aborts.")
        if not detector.calibrate(cap, flip=True):
            logger.error("Calibration failed or cancelled.")
            return 1
        if voice is not None:
            voice.speak("Calibration complete. Let's play.")

        trigger = "watching" if args.watch else "SPACE to analyze"
        print(f"Controls: {'' if args.watch else '[SPACE] analyze | '}[r] reset | [q] quit")
        last_recommendation: int | None = None
        game_over_message: str | None = None
        frame_index = 0

        def discard_pending() -> None:
            # An idle worker is kept: its process has the book loaded and the
            # solver's table warm.
            if worker.busy:
                worker.cancel()

        def analyze(grid: Grid, warped) -> None:
            nonlocal last_recommendation, game_over_message
            result = assistant.assess(grid)
            if result.kind == "rejected":
                print(result.message)
                if not args.watch:
                    # The user asked about this board and it could not be
                    # read: an arrow for the previous one would mislead. In
                    # watch mode a rejected reading is usually the hand that
                    # is playing the recommended move, so the arrow stays.
                    discard_pending()
                    last_recommendation = None
                    print("Let the board settle and press SPACE again, or press 'r' to resync.")
                return
            # A validated reading is ground truth for the current lighting:
            # re-fit the color thresholds to it (committed only if the new
            # profile reproduces this exact reading).
            if warped is not None and detector.adapt_colors(warped, grid):
                logger.debug("Color thresholds adapted to the current lighting.")
            discard_pending()
            last_recommendation = None
            game_over_message = None
            if result.kind == "game_over":
                game_over_message = result.message
                print(f"Game over: {result.message}")
                if voice is not None:
                    voice.speak(result.message.capitalize())
                return
            print(result.message)
            if result.agent_view is not None:
                worker.request(result.agent_view, 1)

        def recommend(display_col: int) -> None:
            # The arrow is drawn in display space (the mirrored frame the
            # grid was classified in); the human counts columns on the
            # physical board, whose left-right order is the opposite.
            nonlocal last_recommendation
            last_recommendation = display_col
            physical_col = detector.physical_col(display_col)
            if worker.error:
                logger.warning("%s", worker.error)
            print(
                f"AI ({ai_color_name}, {worker.active_difficulty}) "
                f"recommends physical column {physical_col + 1}"
            )
            if voice is not None:
                voice.play_move_commentary(physical_col)

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            display = frame.copy()

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                discard_pending()
                assistant.reset()
                stable.reset()
                last_recommendation = None
                game_over_message = None
                print("Board tracking reset: the next analyzed state starts a new history.")

            if (
                args.auto_relocalize
                and frame_index % DEFAULT_RELOCALIZE_INTERVAL == 0
                and detector.relocalize(frame)
            ):
                stable.reset()
                logger.info("Board moved; recalibrated automatically.")
            frame_index += 1

            if args.watch:
                grid, warped = detector.process_frame(frame)
                settled = stable.update(grid)
                # A rejected occlusion may have replaced the filter's last emission.
                # Keep the existing worker, arrow and announcement on recovery.
                if settled is not None:
                    accepted = assistant.validator.last_accepted
                    if accepted is None or not np.array_equal(settled, accepted):
                        analyze(settled, warped)
                    elif warped is not None:
                        # The same position can return under different lighting.
                        detector.adapt_colors(warped, settled)
            elif key == ord(" "):
                if args.auto_relocalize and detector.relocalize(frame):
                    logger.info("Board moved; recalibrated automatically.")
                grid, warped = detector.process_frame(frame)
                if grid is None:
                    discard_pending()
                    last_recommendation = None
                    game_over_message = None
                    print("Could not process board; check calibration.")
                else:
                    print("\nDetected board:")
                    print(grid)
                    analyze(grid, warped)

            # Polled only after a reset or a new reading was handled, so an old
            # result can never be drawn over a newer board.
            move = worker.poll()
            if move is not None:
                recommend(move)

            _put_text(
                display,
                f"AI: {ai_color_name} ({worker.active_difficulty}) | {trigger}",
                30,
                0.7,
                (0, 255, 0),
                2,
            )
            if detector.matrix is not None:
                detector.draw_overlays(display)
            if worker.busy:
                _put_text(display, "AI is thinking...", 60, 1, (0, 255, 255), 2)
            if last_recommendation is not None:
                detector.draw_move(display, last_recommendation)
                recommended = detector.physical_col(last_recommendation) + 1
                _put_text(
                    display, f"AI Recommends: physical column {recommended}", 60, 1, (0, 0, 255), 2
                )
            if game_over_message:
                _put_text(display, game_over_message, 100, 1.5, (255, 0, 255), 3)

            cv2.imshow("Connect 4 - AI Assistant", display)
    finally:
        worker.close()
        cap.release()
        cv2.destroyAllWindows()
        if voice is not None:
            voice.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
