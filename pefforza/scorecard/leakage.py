"""Canonical-key sets, and the leakage checks between datasets.

A measurement is only held out if none of its positions - up to mirror
symmetry - were used to build what it measures. Positions are compared by
:attr:`BitPosition.canonical_key`, so a position and its mirror image count
as the same.

The neural tier's training set (``teacher.npz``, 308k positions, built by
``scripts/build_teacher_set.py``) is too large to commit, so
``scripts/build_training_keys.py`` reduces it to its sorted canonical keys
(``pefforza/agent/data/neural_training_keys.xz``), recording the SHA-256 of
the file they came from and of the model trained on it: a retrained model
without regenerated keys fails the leakage check instead of passing it
against the wrong set.

On-disk format (``.xz``-compressed): an 8-byte magic, a little-endian
``uint32`` count, the 32-byte SHA-256 of the source file, the 32-byte
SHA-256 of the model, then the sorted keys as delta-encoded ``uint64``.
"""

from __future__ import annotations

import lzma
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from pefforza.agent.search.bitboard import COLUMN_MASKS, STRIDE, BitPosition
from pefforza.agent.search.book import DEFAULT_BOOK_PATH, OpeningBook
from pefforza.constants import COLS, ROWS

DEFAULT_TRAINING_KEYS_PATH = DEFAULT_BOOK_PATH.parent / "neural_training_keys.xz"

_MAGIC = b"PFZKEYS1"
_HEADER = struct.Struct("<I32s32s")

# Bit of every board cell (row 0 = top, as in the NumPy board) and of its mirror.
_CELL_BITS = np.array(
    [[1 << (c * STRIDE + ROWS - 1 - r) for c in range(COLS)] for r in range(ROWS)],
    dtype=np.uint64,
)
_MIRROR_BITS = _CELL_BITS[:, ::-1].copy()


@dataclass(frozen=True)
class KeySet:
    """Sorted canonical keys, with the SHA-256 of the data they came from and
    of the model trained on that data."""

    keys: np.ndarray
    source_sha256: str
    model_sha256: str

    def __len__(self) -> int:
        return len(self.keys)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, int):
            return False
        idx = int(np.searchsorted(self.keys, np.uint64(key)))
        return idx < len(self.keys) and int(self.keys[idx]) == key

    def overlap(self, keys: Iterable[int]) -> list[int]:
        """The given keys that are in this set, in their original order."""
        candidates = np.fromiter(keys, dtype=np.uint64)
        hits = np.isin(candidates, self.keys)
        return [int(k) for k in candidates[hits]]


def canonical_keys_of_boards(boards: np.ndarray) -> np.ndarray:
    """Canonical keys of ``(N, 6, 7)`` boards stored from the mover's perspective.

    ``1`` marks the side to move and ``2`` the opponent (the teacher-set
    convention), so ``current`` is the ``1`` cells and ``mask`` all stones.
    """
    if boards.ndim != 3 or boards.shape[1:] != (ROWS, COLS):
        raise ValueError(f"expected (N, {ROWS}, {COLS}) boards, got {boards.shape}")
    mine = boards == 1
    stones = boards != 0
    key = (np.where(mine, _CELL_BITS, 0) + np.where(stones, _CELL_BITS, 0)).sum(axis=(1, 2))
    mirrored = (np.where(mine, _MIRROR_BITS, 0) + np.where(stones, _MIRROR_BITS, 0)).sum(
        axis=(1, 2)
    )
    return np.minimum(key, mirrored).astype(np.uint64)


def _digest(hex_digest: str, name: str) -> bytes:
    try:
        digest = bytes.fromhex(hex_digest)
    except ValueError:
        digest = b""
    if len(digest) != 32:
        raise ValueError(f"{name} must be a SHA-256 hex digest")
    return digest


def save_keys(
    path: Path | str,
    keys: Iterable[int] | np.ndarray,
    *,
    source_sha256: str,
    model_sha256: str,
) -> int:
    """Write the sorted unique ``keys``; returns how many were written."""
    unique = np.unique(np.asarray(list(keys) if not isinstance(keys, np.ndarray) else keys))
    unique = unique.astype(np.uint64)
    header = _HEADER.pack(
        len(unique), _digest(source_sha256, "source_sha256"), _digest(model_sha256, "model_sha256")
    )
    deltas = np.diff(unique, prepend=np.uint64(0)).astype("<u8")
    payload = _MAGIC + header + deltas.tobytes()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(lzma.compress(payload, preset=9 | lzma.PRESET_EXTREME))
    return len(unique)


def load_keys(path: Path | str) -> KeySet:
    raw = lzma.decompress(Path(path).read_bytes())
    if raw[: len(_MAGIC)] != _MAGIC:
        raise ValueError(f"{path} is not a Pefforza key set")
    if len(raw) < len(_MAGIC) + _HEADER.size:
        raise ValueError(f"corrupt key set {path}")
    count, source, model = _HEADER.unpack_from(raw, len(_MAGIC))
    offset = len(_MAGIC) + _HEADER.size
    if len(raw) != offset + 8 * count:
        raise ValueError(f"corrupt key set {path}")
    deltas = np.frombuffer(raw, dtype="<u8", count=count, offset=offset)
    return KeySet(np.cumsum(deltas, dtype=np.uint64), source.hex(), model.hex())


@lru_cache(maxsize=1)
def training_keys() -> KeySet:
    """Canonical keys of every position the bundled neural network was trained on."""
    return load_keys(DEFAULT_TRAINING_KEYS_PATH)


def on_book_line(position: BitPosition, book: OpeningBook) -> bool:
    """Whether ``position`` lies on the book's lines, with either side to move.

    True when the position itself is a book entry, or when it is reached by
    playing a book move from a book entry (the opponent is then to move),
    up to mirroring. The child is compared by canonical key: a symmetric
    entry stores one move, yet its mirror image reaches the same position
    mirrored, which is just as much on the book's line.
    """
    if book.lookup(position) is not None:
        return True
    opponent = position.opponent  # the side that just moved
    for col in range(COLS):
        column = position.mask & COLUMN_MASKS[col]
        if not column:
            continue
        top = 1 << (column.bit_length() - 1)
        if not opponent & top:
            continue
        parent = BitPosition(
            current=opponent ^ top,
            mask=position.mask ^ top,
            moves=position.moves - 1,
            to_move=3 - position.to_move,
        )
        entry = book.lookup(parent)
        if entry is not None and parent.played(entry.move).canonical_key == position.canonical_key:
            return True
    return False


__all__ = [
    "DEFAULT_TRAINING_KEYS_PATH",
    "KeySet",
    "canonical_keys_of_boards",
    "load_keys",
    "on_book_line",
    "save_keys",
    "training_keys",
]
