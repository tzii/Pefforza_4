"""Generate the exact opening book shipped with the ``impossible`` tier.

The book stores, for every position in which the AI is to move up to
``--max-ply`` plies, the move a perfect player makes - *along the lines the
AI itself plays*. The AI's own moves come from the book, so only the
opponent branches: from each AI position the generator plays the book move,
then expands every legal reply. Both colors are covered (AI moving first
and AI moving second).

Moves are strongly optimal (fastest win, slowest loss, draw when neither),
computed by Pascal Pons' native solver - see ``scripts/native_solver.py`` for
how to build it. Ties are broken center-first, the same deterministic order
the Python solver uses. Entries are keyed by
:attr:`pefforza.agent.search.BitPosition.canonical_key`, so mirrored
positions share one entry.

Usage::

    python scripts/build_opening_book.py --solver path/to/c4solver --max-ply 13
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from native_solver import INVALID, NativeSolver  # noqa: E402

from pefforza.agent.search.bitboard import (  # noqa: E402
    COLUMN_MASKS,
    MOVE_ORDER,
    TOTAL_CELLS,
    BitPosition,
)
from pefforza.agent.search.book import DEFAULT_BOOK_PATH, OpeningBook  # noqa: E402

_solver: NativeSolver | None = None


def _init_worker(binary: str) -> None:
    global _solver
    _solver = NativeSolver(binary)


def _analyze(moves: tuple[int, ...]) -> tuple[tuple[int, ...], list[int]]:
    assert _solver is not None
    return moves, _solver.analyze(moves)


def best_move(scores: list[int]) -> int:
    top = max(s for s in scores if s != INVALID)
    return next(c for c in MOVE_ORDER if scores[c] == top)


def _add(frontier: dict[int, tuple[int, ...]], pos: BitPosition, moves: tuple[int, ...]) -> None:
    """Queue ``pos`` once, in its canonical orientation.

    Mirrored positions share a book entry, and center-first tie-breaking is
    not mirror-symmetric (it prefers column 2 over 4), so the move must be
    decided in one fixed orientation - the canonical one - for the book to
    be reproducible regardless of worker scheduling.
    """
    key = pos.canonical_key
    if key in frontier:
        return
    if pos.key != key:
        moves = tuple(6 - c for c in moves)
    frontier[key] = moves


def _load_cache(base: Path | None) -> dict[int, tuple[int, int]]:
    if base is None:
        return {}
    book = OpeningBook.load(base)
    return {
        int(k): (int(m), int(s))
        for k, m, s in zip(book._keys, book._moves, book._scores, strict=True)
    }


def _offbook_positions(all_ply: int) -> dict[int, tuple[int, ...]]:
    """Every legal non-terminal position up to ``all_ply``, in canonical orientation."""
    frontier: dict[int, tuple[int, ...]] = {}
    if all_ply < 0:
        return frontier
    _add(frontier, BitPosition.empty(), ())
    level: list[tuple[BitPosition, tuple[int, ...]]] = [(BitPosition.empty(), ())]
    for _ply in range(all_ply):
        nxt: list[tuple[BitPosition, tuple[int, ...]]] = []
        for pos, moves in level:
            for col in range(7):
                if not pos.can_play(col):
                    continue
                child = pos.played(col)
                if child.previous_player_won or child.is_full:
                    continue
                key = child.canonical_key
                if key in frontier:
                    continue
                child_moves = (*moves, col)
                if child.key != key:
                    child_moves = tuple(6 - c for c in child_moves)
                    child = child.mirror()
                frontier[key] = child_moves
                nxt.append((child, child_moves))
        level = nxt
    return frontier


def build(
    binary: str,
    max_ply: int,
    workers: int,
    *,
    all_ply: int = 8,
    base: Path | None = None,
) -> dict[int, tuple[int, int]]:
    """Return ``{canonical_key: (move, score)}`` for AI lines (<= ``max_ply``)
    and all reachable off-book positions (<= ``all_ply``)."""
    cache = _load_cache(base)
    entries: dict[int, tuple[int, int]] = {}
    # Frontier of AI-to-move positions along book lines, keyed by canonical key -> move list.
    frontier: dict[int, tuple[int, ...]] = {}
    _add(frontier, BitPosition.empty(), ())
    for col in range(7):
        _add(frontier, BitPosition.from_moves([col]), (col,))

    with mp.Pool(workers, initializer=_init_worker, initargs=(binary,)) as pool:
        for ply in range(max_ply + 1):
            level = [m for m in frontier.values() if len(m) == ply]
            if not level:
                continue
            t0 = time.perf_counter()
            to_solve: list[tuple[int, ...]] = []
            resolved: list[tuple[tuple[int, ...], int, int]] = []
            for moves in level:
                pos = BitPosition.from_moves(moves)
                key = pos.canonical_key
                assert pos.key == key, "frontier positions are canonical"
                if key in cache:
                    move, score = cache[key]
                    resolved.append((moves, move, score))
                else:
                    to_solve.append(moves)
            if to_solve:
                for moves, scores in pool.imap_unordered(_analyze, to_solve, chunksize=64):
                    move = best_move(scores)
                    resolved.append((moves, move, scores[move]))
            for moves, move, score in resolved:
                pos = BitPosition.from_moves(moves)
                key = pos.canonical_key
                entries[key] = (move, score)
                after = pos.played(move)
                if after.previous_player_won or after.is_full:
                    continue
                for reply in range(7):
                    if not after.can_play(reply):
                        continue
                    child = after.played(reply)
                    if child.previous_player_won or child.is_full:
                        continue
                    if child.moves <= max_ply:
                        _add(frontier, child, (*moves, move, reply))
            print(
                f"line ply {ply:2d}: {len(level):7d} positions "
                f"({len(to_solve)} solved, {time.perf_counter() - t0:6.1f}s)",
                flush=True,
            )

        if all_ply >= 0:
            t0 = time.perf_counter()
            all_pos = _offbook_positions(all_ply)
            pending: list[tuple[int, ...]] = []
            immediate = 0
            for key, moves in all_pos.items():
                if key in entries:
                    continue
                if key in cache:
                    entries[key] = cache[key]
                    continue
                pos = BitPosition.from_moves(moves)
                wins = pos.winning_moves_mask()
                if wins:
                    move = next(c for c in MOVE_ORDER if wins & COLUMN_MASKS[c])
                    entries[key] = (move, (TOTAL_CELLS + 1 - pos.moves) // 2)
                    immediate += 1
                else:
                    pending.append(moves)
            if pending:
                for moves, scores in pool.imap_unordered(_analyze, pending, chunksize=128):
                    pos = BitPosition.from_moves(moves)
                    move = best_move(scores)
                    key = pos.canonical_key
                    assert pos.key == key, "off-book positions are canonical"
                    entries[key] = (move, scores[move])
            print(
                f"off-book <= ply {all_ply}: {len(all_pos):7d} total, "
                f"{immediate} immediate wins, {len(pending)} solved "
                f"({time.perf_counter() - t0:6.1f}s)",
                flush=True,
            )
    return entries


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--solver", required=True, help="Path to Pons' c4solver binary.")
    p.add_argument("--max-ply", type=int, default=17)
    p.add_argument(
        "--all-ply",
        type=int,
        default=8,
        help="Include all reachable non-terminal positions up to this ply (default: 8; -1 off).",
    )
    p.add_argument(
        "--base",
        type=Path,
        default=None,
        help="Optional existing book to reuse already-solved entries from.",
    )
    p.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    p.add_argument("--out", type=Path, default=DEFAULT_BOOK_PATH)
    args = p.parse_args(argv)

    entries = build(args.solver, args.max_ply, args.workers, all_ply=args.all_ply, base=args.base)
    book = OpeningBook.from_entries(entries, max_ply=max(args.max_ply, args.all_ply))
    book.save(args.out)
    print(f"wrote {len(book)} entries to {args.out} ({args.out.stat().st_size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
