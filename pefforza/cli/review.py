"""Find proven changes in outcome in a game entered as one-based columns."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from concurrent.futures import CancelledError
from dataclasses import dataclass
from threading import Event
from typing import NamedTuple

from pefforza.agent.search.bitboard import BitPosition
from pefforza.agent.search.book import OpeningBook, default_book
from pefforza.agent.search.perfect import PerfectSearchTimeoutError, PerfectSolver
from pefforza.constants import COLS, ROWS

LABELS = {-1: "loss", 0: "draw", 1: "win"}


@dataclass(frozen=True)
class TurningPoint:
    """A proven loss of game value. Turns and columns are one-based for display."""

    turn: int
    played: int
    alternative: int
    outcome: int
    best: int

    def describe(self) -> str:
        player = "X" if self.turn % 2 else "O"
        return (
            f"On move {self.turn}, {player} played column {self.played} ({LABELS[self.outcome]}). "
            f"Try {self.alternative} for a {LABELS[self.best]}."
        )


class Review(NamedTuple):
    changes: list[TurningPoint]
    unresolved: list[int]

    @property
    def human_mistake(self) -> TurningPoint | None:
        return next((point for point in self.changes if point.turn % 2), None)


def replay_code(moves: Sequence[int]) -> str:
    """Convert the game session's zero-based history into a portable sequence."""
    return "".join(str(col + 1) for col in moves)


def _sign(score: int) -> int:
    return (score > 0) - (score < 0)


def _compare(
    before: BitPosition,
    col: int,
    after: BitPosition,
    book: OpeningBook | None,
    solver: PerfectSolver,
    seconds: float,
) -> TurningPoint | None:
    if after.previous_player_won or len(before.legal_columns()) == 1:
        return None  # A winning move or the only legal choice.
    root = book.lookup(before) if book else None
    if root and (root.move == col or root.score < 0):
        return None  # Even a slower win counts. A forced loss cannot get worse.
    wins = before.winning_columns()
    if root or wins:
        # The best outcome is proved. Only the played move needs a score, with
        # the child's perspective reversed because it is now the opponent's turn.
        best, alternative = (_sign(root.score), root.move) if root else (1, wins[0])
        reply = book.lookup(after) if book else None
        score = reply.score if reply else solver.solve(after, weak=True, time_budget=seconds).score
        played = -_sign(score)
    else:
        scores = solver.analyze(before, weak=True, time_budget=seconds)
        alternative, best = max(scores.items(), key=lambda item: item[1])
        played = scores[col]
    if played >= best:
        return None
    return TurningPoint(after.moves, col + 1, alternative + 1, played, best)


def _replay(code: str) -> tuple[list[int], list[BitPosition]]:
    if not 1 <= len(code) <= ROWS * COLS or any(c not in "123456789"[:COLS] for c in code):
        raise ValueError(f"enter 1 to {ROWS * COLS} columns, each from 1 to {COLS}")
    moves = [int(c) - 1 for c in code]
    positions = [BitPosition.empty()]
    for turn, col in enumerate(moves, 1):
        if positions[-1].previous_player_won:
            raise ValueError(f"move {turn} comes after a win")
        if not positions[-1].can_play(col):
            raise ValueError(f"column {col + 1} is full at move {turn}")
        positions.append(positions[-1].played(col))
    return moves, positions


def practice_moves(code: str) -> list[int]:
    """Parse --position for both games before loading an opponent or opening a window."""
    try:
        moves, positions = _replay(code)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if positions[-1].previous_player_won or positions[-1].is_full:
        raise argparse.ArgumentTypeError("the game is already over")
    if len(moves) % 2:
        raise argparse.ArgumentTypeError("end the code after O's move so X can play")
    return moves


def review(
    code: str, seconds: float = 0.1, *, for_retry: bool = False, cancel: Event | None = None
) -> Review:
    """Review both sides, or stop at the first proven X mistake for a desktop retry.

    Each search is bounded. Cancellation between searches discards the entire review.
    """
    if not math.isfinite(seconds) or not 0 < seconds <= 10:
        raise ValueError("seconds per turn must be greater than 0 and at most 10")
    moves, positions = _replay(code)

    solver = PerfectSolver()
    book = default_book()
    changes, unknown = [], []
    for i, col in enumerate(moves):
        if cancel is not None and cancel.is_set():
            raise CancelledError
        if for_retry and positions[i].to_move != 1:
            continue
        try:
            point = _compare(positions[i], col, positions[i + 1], book, solver, seconds)
        except PerfectSearchTimeoutError:
            unknown.append(i + 1)
            continue
        if point:
            changes.append(point)
            if for_retry:
                break
    return Review(changes, unknown)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("moves", help=f"columns 1 to {COLS}, in order, e.g. 4433221")
    parser.add_argument(
        "--seconds", type=float, default=0.1, help="seconds per turn (default 0.1, maximum 10)"
    )
    args = parser.parse_args(argv)
    try:
        result = review(args.moves, args.seconds)
    except ValueError as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return 130
    changes, unknown = result
    if unknown:
        print("Unresolved turns (time limit):", ", ".join(map(str, unknown)))
    if not changes:
        print("No proven drop in outcome." if unknown else "Every move preserved the best outcome.")
        return 0
    first = changes[0]
    if unknown and unknown[0] < first.turn:
        print("Proven mistakes with perfect play. An earlier turn is unresolved.")
    else:
        print(f"First turning point with perfect play at move {first.turn}.")
    for point in changes:
        print(point.describe())
    prefix = args.moves[: first.turn - 1]
    board = BitPosition.from_moves(int(c) - 1 for c in prefix).to_board()
    print(f"Before move {first.turn}")
    for row in board:
        print(" ".join(".XO"[cell] for cell in row))
    print(" ".join(str(i + 1) for i in range(COLS)))
    print(f"Alternative line: {prefix}{first.alternative}")
    human = result.human_mistake
    if human is not None:
        setup = args.moves[: human.turn - 1]
        option = f" --position {setup}" if setup else ""
        print(f"Retry move {human.turn} as X: pefforza-cli{option}")
        print(f"Retry move {human.turn} as X: pefforza-gui{option}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
