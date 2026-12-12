"""Pascal Pons' six solver benchmark sets: exact scores published outside the project.

The files are not redistributed (no license): :func:`load_set` downloads
them into a local cache and verifies the SHA-256 recorded in
``pefforza/scorecard/ground-truth/pons-benchmark/SHA256SUMS``. Provenance
and license status: that directory's ``README.md``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from pefforza.agent.search.bitboard import BitPosition
from pefforza.agent.search.book import OpeningBook, default_book
from pefforza.agent.search.perfect import PerfectSearchTimeoutError, PerfectSolver
from pefforza.constants import COLS
from pefforza.scorecard.datasets import DATA_DIR, DatasetError, fetch
from pefforza.scorecard.grading import rate, seconds_metric

logger = logging.getLogger(__name__)

DATASET_DIR = DATA_DIR / "pons-benchmark"
BASE_URL = "http://blog.gamesolver.org/data/"
SOURCE_URL = "http://blog.gamesolver.org/solving-connect-four/02-test-protocol/"

# File name -> the tutorial's name for the set, easiest first.
SETS: dict[str, str] = {
    "Test_L3_R1": "End-Easy",
    "Test_L2_R1": "Middle-Easy",
    "Test_L2_R2": "Middle-Medium",
    "Test_L1_R1": "Begin-Easy",
    "Test_L1_R2": "Begin-Medium",
    "Test_L1_R3": "Begin-Hard",
}


@dataclass(frozen=True, slots=True)
class PonsPosition:
    moves: str  # columns played, 1-based, as in the file
    position: BitPosition
    score: int  # exact score for the side to move


def parse(text: str, name: str = "<text>") -> list[PonsPosition]:
    """Parse ``moves score`` lines; every move sequence must be legal and the game not over."""
    rows = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 2 or not fields[0].isdigit():
            raise DatasetError(f"{name} line {number}: unexpected format {line!r}")
        moves, score = fields[0], int(fields[1])
        position = BitPosition.empty()
        for digit in moves:
            col = int(digit) - 1
            if not 0 <= col < COLS or not position.can_play(col) or position.previous_player_won:
                raise DatasetError(f"{name} line {number}: illegal move sequence {moves}")
            position = position.played(col)
        if position.previous_player_won or position.is_full:
            raise DatasetError(f"{name} line {number}: the game is already over after {moves}")
        rows.append(PonsPosition(moves, position, score))
    return rows


def load_set(name: str, *, cache: Path | None = None) -> list[PonsPosition]:
    """One benchmark set, downloaded on first use and verified against its checksum."""
    if name not in SETS:
        raise KeyError(f"unknown Pons set {name!r}; expected one of {sorted(SETS)}")
    data = fetch(DATASET_DIR, name, BASE_URL + name, cache=cache)
    return parse(data.decode("ascii"), name)


def pons_metrics(
    *,
    strides: Mapping[str, int],
    time_budget: float,
    cache: Path | None = None,
    book: OpeningBook | None = None,
) -> dict[str, dict[str, object]]:
    """The solver on every ``strides[name]``-th position of each set; the book on all of them."""
    book = default_book() if book is None else book
    metrics: dict[str, dict[str, object]] = {}
    in_book = book_agree = 0
    solver = PerfectSolver(table_size_bits=21)
    for name in SETS:
        rows = load_set(name, cache=cache)
        for row in rows:
            entry = book.lookup(row.position) if book is not None else None
            if entry is not None:
                in_book += 1
                book_agree += entry.score == row.score
        if name not in strides:
            continue
        sample = rows[:: strides[name]]
        correct = unfinished = 0
        wrong: list[str] = []
        seconds: list[float] = []
        for row in sample:
            solver.clear_cache()
            start = time.perf_counter()
            try:
                result = solver.solve(row.position, time_budget=time_budget)
            except PerfectSearchTimeoutError:
                unfinished += 1
            else:
                if result.score == row.score:
                    correct += 1
                else:
                    wrong.append(row.moves)
            seconds.append(time.perf_counter() - start)
        logger.info("pons %s: %d positions in %.1fs", name, len(sample), sum(seconds))
        prefix = f"pons.{name.removeprefix('Test_')}"
        metrics[f"{prefix}.exact_match"] = rate(correct, len(sample), deterministic=unfinished == 0)
        # A proof that contradicts the published score is a bug however fast the CPU.
        metrics[f"{prefix}.wrong"] = {
            "kind": "count",
            "value": len(wrong),
            "better": "lower",
            "deterministic": True,
        }
        metrics[f"{prefix}.unfinished"] = {
            "kind": "count",
            "value": unfinished,
            "better": "lower",
            "deterministic": False,
        }
        metrics[f"{prefix}.mean_seconds"] = seconds_metric(sum(seconds) / len(seconds))
        metrics[f"{prefix}.max_seconds"] = seconds_metric(max(seconds))
        metrics[f"{prefix}.sample"] = {
            "kind": "info",
            "value": {
                "set": SETS[name],
                "stride": strides[name],
                "time_budget": time_budget,
                "wrong": wrong,
            },
        }
    metrics["pons.book.exact_match"] = rate(book_agree, in_book, deterministic=True)
    return metrics


__all__ = [
    "BASE_URL",
    "SETS",
    "SOURCE_URL",
    "PonsPosition",
    "load_set",
    "parse",
    "pons_metrics",
]
