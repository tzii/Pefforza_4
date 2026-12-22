"""The held-out set: mid-game positions the engine never learned from.

``pefforza/agent/data/heldout_positions.json`` (built by
``scripts/build_heldout_set.py``) holds off-book mid-game positions with the
exact score of every column from the pinned native solver. Every position is
disjoint - by canonical key, so a mirror image counts as the same position -
from:

* the opening book's lines: book entries, and positions one book move after
  an entry (:func:`pefforza.scorecard.leakage.on_book_line`);
* the neural tier's training set (``neural_training_keys.xz``);
* the oracle set.

:func:`leakage_metrics` re-proves this on every scorecard run instead of
trusting the builder, and checks that the file records the book, oracle,
training set and model it was built against: rebuilding any of them without
rebuilding the held-out set fails the check.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from pefforza.agent.oracle import (
    DEFAULT_HELDOUT_PATH,
    DEFAULT_ORACLE_PATH,
    OraclePosition,
    load_oracle_positions,
)
from pefforza.agent.search.bitboard import BitPosition
from pefforza.agent.search.book import DEFAULT_BOOK_PATH, OpeningBook, default_book
from pefforza.constants import DEFAULT_MODEL_PATH
from pefforza.scorecard.leakage import (
    DEFAULT_TRAINING_KEYS_PATH,
    KeySet,
    on_book_line,
    training_keys,
)

# Names under which the held-out file records what it was built against.
BOOK = "opening_book.xz"
ORACLE = "oracle_positions.json"
TEACHER = "teacher.npz"
TRAINING_KEYS = DEFAULT_TRAINING_KEYS_PATH.name
MODEL = "notebook_model.zip"


@dataclass(frozen=True)
class HeldoutSet:
    positions: tuple[OraclePosition, ...]
    seed: int
    generator: dict[str, Any]
    disjoint_from: dict[str, str]
    excluded: dict[str, int]


def load_heldout(path: Path | str = DEFAULT_HELDOUT_PATH) -> HeldoutSet:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return HeldoutSet(
        positions=tuple(load_oracle_positions(path)),
        seed=int(data["seed"]),
        generator=dict(data["generator"]),
        disjoint_from=dict(data["disjoint_from"]),
        excluded=dict(data["excluded_candidates"]),
    )


@lru_cache(maxsize=1)
def default_heldout() -> HeldoutSet:
    return load_heldout()


def sha256_file(path: Path | str, *, text: bool = False) -> str:
    """SHA-256 of a file; ``text`` files are hashed in their repository (LF) form."""
    data = Path(path).read_bytes()
    if text:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def current_sources(training: KeySet | None = None) -> dict[str, str]:
    """SHA-256 of what a held-out set must be disjoint from, as bundled now."""
    training = training_keys() if training is None else training
    return {
        BOOK: sha256_file(DEFAULT_BOOK_PATH),
        ORACLE: sha256_file(DEFAULT_ORACLE_PATH, text=True),
        # The digest the keys file claims for its source, and the file itself:
        # the claim alone would not notice changed keys.
        TEACHER: training.source_sha256,
        TRAINING_KEYS: sha256_file(DEFAULT_TRAINING_KEYS_PATH),
        MODEL: sha256_file(DEFAULT_MODEL_PATH),
    }


@dataclass(frozen=True)
class Leakage:
    """Overlaps of a held-out set with everything it must be disjoint from."""

    n: int
    duplicates: int
    training: int
    book_line: int
    oracle: int
    stale_records: tuple[str, ...]  # recorded sources that no longer match
    keys_match_model: bool  # the training keys describe the bundled model

    @property
    def clean(self) -> bool:
        return (
            self.duplicates == self.training == self.book_line == self.oracle == 0
            and not self.stale_records
            and self.keys_match_model
        )


def find_leakage(
    heldout: HeldoutSet,
    *,
    book: OpeningBook | None,
    training: KeySet,
    oracle: list[OraclePosition],
    sources: dict[str, str],
) -> Leakage:
    if book is None:
        raise RuntimeError("the opening book is unavailable; book lines cannot be checked")
    positions = [BitPosition.from_moves(p.moves) for p in heldout.positions]
    keys = [p.canonical_key for p in positions]
    oracle_keys = {BitPosition.from_moves(p.moves).canonical_key for p in oracle}
    return Leakage(
        n=len(keys),
        duplicates=len(keys) - len(set(keys)),
        training=len(training.overlap(keys)),
        book_line=sum(on_book_line(p, book) for p in positions),
        oracle=sum(k in oracle_keys for k in keys),
        stale_records=tuple(
            sorted(
                name
                for name, digest in sources.items()
                if heldout.disjoint_from.get(name) != digest
            )
        ),
        keys_match_model=training.model_sha256 == sources[MODEL],
    )


def oracle_training_overlap(oracle: list[OraclePosition], training: KeySet) -> dict[str, int]:
    """How many oracle positions, per source, are in the neural training set."""
    overlap: dict[str, int] = {}
    for source in sorted({p.source for p in oracle}):
        keys = [BitPosition.from_moves(p.moves).canonical_key for p in oracle if p.source == source]
        overlap[source] = len(training.overlap(keys))
    overlap["positions"] = len(oracle)
    return overlap


def leakage_metrics(heldout: HeldoutSet | None = None) -> dict[str, dict[str, object]]:
    """``heldout.disjoint`` (a check) and the oracle's overlap with the training set."""
    heldout = default_heldout() if heldout is None else heldout
    training = training_keys()
    oracle = load_oracle_positions()
    sources = current_sources(training)
    found = find_leakage(
        heldout, book=default_book(), training=training, oracle=oracle, sources=sources
    )
    plies = [p.ply for p in heldout.positions]
    return {
        "heldout.disjoint": {
            "kind": "check",
            "value": found.clean,
            "n": found.n,
            "overlaps": {
                "duplicates": found.duplicates,
                "book_line": found.book_line,
                "training": found.training,
                "oracle": found.oracle,
            },
            "stale_records": list(found.stale_records),
            "keys_match_model": found.keys_match_model,
            "sources": sources,
            "plies": [min(plies), max(plies)],
            "seed": heldout.seed,
            "generator": heldout.generator,
            "excluded_candidates": heldout.excluded,
        },
        "oracle.neural_training_overlap": {
            "kind": "info",
            "value": oracle_training_overlap(oracle, training),
        },
    }


__all__ = [
    "BOOK",
    "MODEL",
    "ORACLE",
    "TEACHER",
    "HeldoutSet",
    "Leakage",
    "current_sources",
    "default_heldout",
    "find_leakage",
    "leakage_metrics",
    "load_heldout",
    "oracle_training_overlap",
    "sha256_file",
]
