"""John Tromp's 8-ply database (UCI #26) as ground truth from outside the project.

The database lists every legal 8-ply Connect Four position in which neither
player has won and the next move is not forced, one per mirror pair, with
the game-theoretic value for the first player, who is to move. It was
computed by John Tromp in 1995, long before Pefforza, so agreeing with it
checks the rules, the opening book and the exact solver against
independent work. Provenance, license and checksum:
``pefforza/scorecard/ground-truth/uci-connect-4/README.md``.
"""

from __future__ import annotations

import io
import logging
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pefforza.agent.search.bitboard import (
    BOARD_MASK,
    BOTTOM_MASK,
    COLUMN_MASKS,
    STRIDE,
    BitPosition,
    compute_winning_positions,
    has_alignment,
    mirror_bits,
)
from pefforza.agent.search.book import OpeningBook, default_book
from pefforza.agent.search.perfect import PerfectSearchTimeoutError, PerfectSolver
from pefforza.constants import COLS, ROWS
from pefforza.scorecard.datasets import DATA_DIR, DatasetError, verified_bytes
from pefforza.scorecard.grading import rate
from pefforza.scorecard.perft import positions_at

logger = logging.getLogger(__name__)

DATASET_DIR = DATA_DIR / "uci-connect-4"
ARCHIVE = DATASET_DIR / "connect+4.zip"
MEMBER = "connect-4.data.Z"
SOURCE_URL = "https://archive.ics.uci.edu/dataset/26/connect+4"
CITATION = (
    "Tromp, J. (1995). Connect-4 [Dataset]. UCI Machine Learning Repository. "
    "https://doi.org/10.24432/C59P43"
)
PLY = 8
EXPECTED_POSITIONS = 67_557
_VALUES = {"win": 1, "draw": 0, "loss": -1}


# ------------------------------------------------------------ decompression


def unlzw(data: bytes) -> bytes:
    """Decompress a Unix ``compress`` (``.Z``, LZW) stream.

    The standard library has no reader for this 1980s format, which is the
    one the UCI archive uses. Codes are little-endian and start 9 bits wide;
    each time the code width grows - and after a CLEAR code in block mode -
    the writer pads the current group of eight codes, so the reader skips to
    the next multiple of ``8 * width`` bits.
    """
    if len(data) < 3 or data[:2] != b"\x1f\x9d":
        raise ValueError("not a compress (.Z) stream")
    max_bits = data[2] & 0x1F
    block_mode = bool(data[2] & 0x80)
    if not 9 <= max_bits <= 16:
        raise ValueError(f"unsupported maximum code width {max_bits}")
    table_limit = 1 << max_bits
    clear_code = 256 if block_mode else -1

    def fresh_table() -> list[bytes]:
        table = [bytes([i]) for i in range(256)]
        if block_mode:
            table.append(b"")  # code 256 is CLEAR, never output
        return table

    table = fresh_table()
    width = 9
    bit = group_start = 24
    end = len(data) * 8
    padded = data + b"\0\0\0"
    out = bytearray()
    previous: bytes | None = None

    def skip_to_group_end(position: int) -> int:
        group = width * 8
        return group_start + -(-(position - group_start) // group) * group

    while True:
        if len(table) > (1 << width) - 1 and width < max_bits:
            bit = group_start = skip_to_group_end(bit)
            width += 1
        if bit + width > end:
            break
        chunk = int.from_bytes(padded[bit >> 3 : (bit >> 3) + 3], "little")
        code = (chunk >> (bit & 7)) & ((1 << width) - 1)
        bit += width
        if code == clear_code:
            bit = group_start = skip_to_group_end(bit)
            table = fresh_table()
            width = 9
            previous = None
            continue
        if previous is None:
            if code > 255:
                raise ValueError("corrupt compress stream: first code is not a literal")
            entry = table[code]
        elif code < len(table):
            entry = table[code]
            if len(table) < table_limit:
                table.append(previous + entry[:1])
        elif code == len(table):
            entry = previous + previous[:1]
            if len(table) < table_limit:
                table.append(entry)
        else:
            raise ValueError(f"corrupt compress stream: code {code} beyond table size")
        out += entry
        previous = entry
    return bytes(out)


# ------------------------------------------------------------------ loading


@dataclass(frozen=True, slots=True)
class TrompPosition:
    """One database row: ``x`` (the first player) to move, ``value`` for ``x``."""

    line: int  # 1-based line number in connect-4.data
    position: BitPosition
    value: int  # 1 win, 0 draw, -1 loss


def parse(text: str) -> list[TrompPosition]:
    """Parse ``connect-4.data``: 42 cells (``a1..a6``, ``b1..b6``, ...) then the class.

    Letters are columns left to right and digits rows from the bottom up.
    Every row is checked to be a legal 8-ply position with no four in a row.
    """
    rows = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.strip().split(",")
        if len(fields) != ROWS * COLS + 1 or fields[-1] not in _VALUES:
            raise DatasetError(f"line {number}: unexpected format {line!r}")
        x = o = 0
        for index, cell in enumerate(fields[:-1]):
            col, height = divmod(index, ROWS)
            bit = 1 << (col * STRIDE + height)
            if cell == "x":
                x |= bit
            elif cell == "o":
                o |= bit
            elif cell != "b":
                raise DatasetError(f"line {number}: unexpected cell {cell!r}")
        mask = x | o
        for col in range(COLS):
            stack = (mask & COLUMN_MASKS[col]) >> (col * STRIDE)
            if stack & (stack + 1):
                raise DatasetError(f"line {number}: floating stone in column {col}")
        if x.bit_count() != PLY // 2 or o.bit_count() != PLY // 2:
            raise DatasetError(f"line {number}: not an {PLY}-ply position with x to move")
        if has_alignment(x) or has_alignment(o):
            raise DatasetError(f"line {number}: the game is already won")
        position = BitPosition(current=x, mask=mask, moves=PLY, to_move=1)
        rows.append(TrompPosition(number, position, _VALUES[fields[-1]]))
    return rows


@lru_cache(maxsize=1)
def load_tromp(archive: Path = ARCHIVE) -> tuple[TrompPosition, ...]:
    """Every database row, after verifying the archive's recorded SHA-256."""
    with zipfile.ZipFile(io.BytesIO(verified_bytes(archive))) as bundle:
        compressed = bundle.read(MEMBER)
    return tuple(parse(unlzw(compressed).decode("ascii")))


# --------------------------------------------------------------- the set


def _canonical(current: int, mask: int) -> int:
    key = current + mask
    mirrored = mirror_bits(current) + mirror_bits(mask)
    return min(key, mirrored)


@lru_cache(maxsize=1)
def unforced_positions(ply: int = PLY) -> frozenset[int]:
    """Canonical keys of the positions the database should hold, from Pefforza's rules.

    Every legal ``ply``-ply position where nobody has four in a row, the side
    to move has no immediate win and the opponent has no immediate win to
    block - so the next move is not forced - counted once per mirror pair.
    """
    keys = set()
    for current, mask in positions_at(ply):
        opponent = current ^ mask
        if has_alignment(opponent) or has_alignment(current):
            continue
        playable = (mask + BOTTOM_MASK) & BOARD_MASK
        if compute_winning_positions(current, mask) & playable:
            continue  # the side to move wins at once
        if compute_winning_positions(opponent, mask) & playable:
            continue  # the side to move must block
        keys.add(_canonical(current, mask))
    return frozenset(keys)


# ----------------------------------------------------------------- metrics


def _sign(score: int) -> int:
    return (score > 0) - (score < 0)


def tromp_metrics(
    *, stride: int, time_budget: float, book: OpeningBook | None = None
) -> dict[str, dict[str, object]]:
    """Rules, book and solver against the database; the solver on every ``stride``-th row."""
    rows = load_tromp()
    metrics: dict[str, dict[str, object]] = {}

    keys = [row.position.canonical_key for row in rows]
    generated = unforced_positions()
    classes = Counter({1: "win", 0: "draw", -1: "loss"}[row.value] for row in rows)
    metrics["tromp.positions_match_rules"] = {
        "kind": "check",
        "value": len(rows) == EXPECTED_POSITIONS
        and len(set(keys)) == len(rows)
        and set(keys) == generated,
        "rows": len(rows),
        "distinct": len(set(keys)),
        "generated": len(generated),
        "classes": dict(classes),
        "source": SOURCE_URL,
    }

    book = default_book() if book is None else book
    in_book = agree = 0
    for row in rows:
        entry = book.lookup(row.position) if book is not None else None
        if entry is not None:
            in_book += 1
            agree += _sign(entry.score) == row.value
    metrics["tromp.book.wdl_match"] = rate(agree, in_book, deterministic=True)

    solver = PerfectSolver(table_size_bits=21)
    sample = rows[::stride]
    correct = unfinished = 0
    wrong: list[int] = []
    start = time.perf_counter()
    for row in sample:
        solver.clear_cache()
        try:
            result = solver.solve(row.position, weak=True, time_budget=time_budget)
        except PerfectSearchTimeoutError:
            unfinished += 1
            continue
        if _sign(result.score) == row.value:
            correct += 1
        else:
            wrong.append(row.line)
    logger.info("tromp solver: %d positions in %.1fs", len(sample), time.perf_counter() - start)
    metrics["tromp.solver.wdl_match"] = rate(correct, len(sample), deterministic=unfinished == 0)
    # A proof that disagrees with the database is a bug however fast the CPU.
    metrics["tromp.solver.wrong"] = {
        "kind": "count",
        "value": len(wrong),
        "better": "lower",
        "deterministic": True,
    }
    metrics["tromp.solver.unfinished"] = {
        "kind": "count",
        "value": unfinished,
        "better": "lower",
        "deterministic": False,
    }
    metrics["tromp.solver.sample"] = {
        "kind": "info",
        "value": {"stride": stride, "time_budget": time_budget, "wrong_lines": wrong},
    }
    return metrics


__all__ = [
    "ARCHIVE",
    "CITATION",
    "EXPECTED_POSITIONS",
    "SOURCE_URL",
    "TrompPosition",
    "load_tromp",
    "parse",
    "tromp_metrics",
    "unforced_positions",
    "unlzw",
]
