"""Static evaluations operating directly on bitboards.

:func:`evaluate_bit_position` intentionally matches
:func:`pefforza.agent.minimax.evaluate_position`, so performance/correctness
comparisons isolate the board representation rather than silently changing
playing style. :func:`evaluate_threats` is what the ``hard`` tier plays with:
it also knows which rows make a threat worth having.
"""

from __future__ import annotations

from pefforza.constants import COLS, ROWS, WIN_LENGTH

from .bitboard import (
    BOARD_MASK,
    BOTTOM_MASK,
    CENTER_MASK,
    BitPosition,
    bit_for_cell,
    compute_winning_positions,
)


def _window_masks() -> tuple[int, ...]:
    masks: list[int] = []

    for r in range(ROWS):
        for c in range(COLS - WIN_LENGTH + 1):
            masks.append(sum(bit_for_cell(r, c + i) for i in range(WIN_LENGTH)))

    for c in range(COLS):
        for r in range(ROWS - WIN_LENGTH + 1):
            masks.append(sum(bit_for_cell(r + i, c) for i in range(WIN_LENGTH)))

    for r in range(ROWS - WIN_LENGTH + 1):
        for c in range(COLS - WIN_LENGTH + 1):
            masks.append(sum(bit_for_cell(r + i, c + i) for i in range(WIN_LENGTH)))

    for r in range(WIN_LENGTH - 1, ROWS):
        for c in range(COLS - WIN_LENGTH + 1):
            masks.append(sum(bit_for_cell(r - i, c + i) for i in range(WIN_LENGTH)))

    return tuple(masks)


WINDOW_MASKS = _window_masks()


def evaluate_bit_position(position: BitPosition) -> int:
    """Match the legacy matrix heuristic from the current player's view."""
    own = position.current
    opp = position.opponent
    score = 3 * (own & CENTER_MASK).bit_count()

    for window in WINDOW_MASKS:
        p = (own & window).bit_count()
        o = (opp & window).bit_count()
        e = WIN_LENGTH - p - o

        if p == 4:
            score += 100
        elif p == 3 and e == 1:
            score += 5
        elif p == 2 and e == 2:
            score += 2
        elif o == 3 and e == 1:
            score -= 4

    return score


# ------------------------------------------------------ the `hard` evaluation

# Fitted by scripts/fit_hard_evaluation.py on positions labelled by the exact
# solver, none of them in an evaluation set; regenerate, never hand-edit. All
# values are for the first player.
WEIGHT_SCALE = 20
# A stone on each cell, from the edge column to the center one (the board is
# symmetric), bottom row first; the opposite for a second player's stone.
CELL_WEIGHTS: tuple[tuple[int, ...], ...] = (
    (-7, -5, -2, 2, -3, 5),
    (-6, -2, 3, 7, 3, -2),
    (-6, 1, 4, 4, 0, -8),
    (-5, 6, 10, 2, 2, -4),
)
# An empty cell, not playable yet, that would complete a four, by row from the
# bottom. The columns fill up in pairs, so late in the game the first player
# gets to play the odd rows (1, 3, 5) and the second player the even ones: a
# threat there usually decides the game, and on another row it rarely does.
FIRST_THREAT_WEIGHTS = (0, -5, 21, -2, 6, -2)
SECOND_THREAT_WEIGHTS = (0, -14, -2, -8, 2, -5)
BIAS, TO_MOVE_WEIGHT = (2, 1)

# The side to move wins at once: beyond any sum of the weights, below a mate
# the search has actually seen.
WIN_NEXT_SCORE = 5_000


def _row_mask(row: int) -> int:
    """One row, counted from the bottom."""
    return sum(bit_for_cell(ROWS - 1 - row, col) for col in range(COLS))


def _cell_pair_mask(col: int, row: int) -> int:
    """A cell and its mirror image, with ``row`` counted from the bottom."""
    return bit_for_cell(ROWS - 1 - row, col) | bit_for_cell(ROWS - 1 - row, COLS - 1 - col)


_ROW_MASKS = tuple(_row_mask(row) for row in range(ROWS))
_CELL_MASKS = tuple(
    _cell_pair_mask(col, row) for col in range((COLS + 1) // 2) for row in range(ROWS)
)


def _weighted(masks: tuple[int, ...], weights: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    return tuple((mask, weight) for mask, weight in zip(masks, weights, strict=True) if weight)


_CELL_TERMS = _weighted(_CELL_MASKS, tuple(w for col in CELL_WEIGHTS for w in col))
_FIRST_THREAT_TERMS = _weighted(_ROW_MASKS, FIRST_THREAT_WEIGHTS)
_SECOND_THREAT_TERMS = _weighted(_ROW_MASKS, SECOND_THREAT_WEIGHTS)


def _sides(position: BitPosition) -> tuple[int, int, int, int]:
    """First and second player's stones, then their threats on cells not playable yet."""
    mask = position.mask
    first = position.current if position.moves % 2 == 0 else position.opponent
    second = mask ^ first
    waiting = BOARD_MASK & ~mask & ~(mask + BOTTOM_MASK)
    return (
        first,
        second,
        compute_winning_positions(first, mask) & waiting,
        compute_winning_positions(second, mask) & waiting,
    )


def threat_features(position: BitPosition) -> list[int]:
    """What :func:`evaluate_threats` weighs, in the order of its weight tables."""
    first, second, first_threats, second_threats = _sides(position)
    return [
        *((first & m).bit_count() - (second & m).bit_count() for m in _CELL_MASKS),
        *((first_threats & m).bit_count() for m in _ROW_MASKS),
        *((second_threats & m).bit_count() for m in _ROW_MASKS),
        1,
        1 if position.moves % 2 == 0 else -1,
    ]


def evaluate_threats(position: BitPosition) -> int:
    """Score for the side to move, from its stones and the threats of both sides."""
    if position.winning_moves_mask():
        return WIN_NEXT_SCORE
    first, second, first_threats, second_threats = _sides(position)
    score = BIAS
    for mask, weight in _CELL_TERMS:
        score += weight * ((first & mask).bit_count() - (second & mask).bit_count())
    if first_threats:
        for mask, weight in _FIRST_THREAT_TERMS:
            score += weight * (first_threats & mask).bit_count()
    if second_threats:
        for mask, weight in _SECOND_THREAT_TERMS:
            score += weight * (second_threats & mask).bit_count()
    return score + TO_MOVE_WEIGHT if position.moves % 2 == 0 else TO_MOVE_WEIGHT - score


__all__ = [
    "WEIGHT_SCALE",
    "WINDOW_MASKS",
    "WIN_NEXT_SCORE",
    "evaluate_bit_position",
    "evaluate_threats",
    "threat_features",
]
