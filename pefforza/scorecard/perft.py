"""Perft: count legal Connect Four positions per ply against OEIS A212693.

A212693 is "Number of legal 7 X 6 Connect-Four positions after n plies".
The counts include positions in which the last move won the game, but a
won position has no successors; mirror images count separately. Counting
the same way exercises move generation and win detection against a number
computed by other people (John Tromp; Edelkamp and Kissmann).
"""

from __future__ import annotations

from pefforza.agent.search.bitboard import BOTTOM_MASKS, COLUMN_MASKS, TOP_MASKS, has_alignment

# Terms a(0)..a(14) of https://oeis.org/A212693, from the b-file
# https://oeis.org/A212693/b212693.txt (credited to John Tromp), retrieved
# 2026-12-11, SHA-256 ee234214b88b2590f2fb361014123d31a31555a5a5dafad75b8b3ab5d99fd7bd.
# OEIS content is licensed CC BY-SA 4.0; these are bare counts, cited here.
OEIS_A212693: tuple[int, ...] = (
    1,
    7,
    49,
    238,
    1120,
    4263,
    16422,
    54859,
    184275,
    558186,
    1662623,
    4568683,
    12236101,
    30929111,
    75437595,
)
OEIS_URL = "https://oeis.org/A212693"

_COLUMNS = tuple(zip(BOTTOM_MASKS, COLUMN_MASKS, TOP_MASKS, strict=True))


def count_positions(max_ply: int) -> list[int]:
    """Number of distinct legal positions after 0..``max_ply`` plies.

    Breadth-first over ``(current, mask)`` bitboard pairs; a position whose
    previous mover has four in a row is counted but not expanded.
    """
    if not 0 <= max_ply < len(OEIS_A212693):
        raise ValueError(f"max_ply must be in [0, {len(OEIS_A212693) - 1}]")
    counts = []
    frontier: set[tuple[int, int]] = {(0, 0)}
    for ply in range(max_ply + 1):
        counts.append(len(frontier))
        if ply == max_ply:
            break
        successors: set[tuple[int, int]] = set()
        for current, mask in frontier:
            opponent = current ^ mask
            if has_alignment(opponent):
                continue
            for bottom, column, top in _COLUMNS:
                if not mask & top:
                    successors.add((opponent, mask | ((mask + bottom) & column)))
        frontier = successors
    return counts


__all__ = ["OEIS_A212693", "OEIS_URL", "count_positions"]
