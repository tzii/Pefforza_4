"""Tests for the external datasets: checksums, the .Z decoder and Tromp's 8-ply database."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest

from pefforza.agent.search import BitPosition
from pefforza.agent.search.book import OpeningBook
from pefforza.agent.search.perfect import PerfectResult
from pefforza.scorecard.datasets import DatasetError, recorded_sha256, verified_bytes
from pefforza.scorecard.tromp import (
    ARCHIVE,
    EXPECTED_POSITIONS,
    load_tromp,
    parse,
    tromp_metrics,
    unforced_positions,
    unlzw,
)

# ------------------------------------------------------------- datasets


def test_every_dataset_directory_has_a_license_readme_and_checksums():
    directory = ARCHIVE.parent
    assert (directory / "LICENSE.md").read_text(encoding="utf-8").count("CC BY 4.0") >= 1
    assert "10.24432/C59P43" in (directory / "README.md").read_text(encoding="utf-8")
    assert (
        recorded_sha256(directory, ARCHIVE.name) == hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    )


def test_a_changed_file_is_refused(tmp_path: Path):
    copy = tmp_path / ARCHIVE.name
    shutil.copy(ARCHIVE.parent / "SHA256SUMS", tmp_path / "SHA256SUMS")
    data = ARCHIVE.read_bytes()
    copy.write_bytes(data[:-1] + bytes([data[-1] ^ 0xFF]))
    with pytest.raises(DatasetError, match="does not match"):
        verified_bytes(copy)
    with pytest.raises(DatasetError, match="not listed"):
        recorded_sha256(tmp_path, "other.zip")
    with pytest.raises(DatasetError, match="cannot read"):
        recorded_sha256(tmp_path / "missing", "x")
    (tmp_path / "SHA256SUMS").write_text(f"{'0' * 64}  gone.zip\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="cannot read"):
        verified_bytes(tmp_path / "gone.zip")


# ---------------------------------------------------------------- unlzw


def _compress(data: bytes) -> bytes:
    """Minimal Unix `compress` writer: block mode, 9-bit codes only (short inputs)."""
    table = {bytes([i]): i for i in range(256)}
    next_code, codes, current = 257, [], b""
    for byte in data:
        candidate = current + bytes([byte])
        if candidate in table:
            current = candidate
            continue
        codes.append(table[current])
        table[candidate] = next_code
        next_code += 1
        current = bytes([byte])
    if current:
        codes.append(table[current])
    assert next_code <= 512, "input too long for a 9-bit-only writer"
    packed = sum(code << (9 * i) for i, code in enumerate(codes))
    return b"\x1f\x9d\x90" + packed.to_bytes(-(-9 * len(codes) // 8), "little")


@pytest.mark.parametrize(
    "text", [b"a", b"aaaaaaaaaa", b"abababababababab" * 3, b"TOBEORNOTTOBEORTOBEORNOT"]
)
def test_unlzw_round_trips(text):
    assert unlzw(_compress(text)) == text


def test_unlzw_rejects_bad_streams():
    with pytest.raises(ValueError, match="not a compress"):
        unlzw(b"PK\x03\x04")
    with pytest.raises(ValueError, match="unsupported"):
        unlzw(b"\x1f\x9d\x88")
    with pytest.raises(ValueError, match="first code"):
        unlzw(b"\x1f\x9d\x90\xff\x01")  # 9-bit code 0x1ff as the first code
    with pytest.raises(ValueError, match="beyond table size"):
        unlzw(b"\x1f\x9d\x90\x61\xfc\x03")  # 'a', then code 0x1fe


# ---------------------------------------------------------------- parse


def _row(cells: dict[str, str], label: str = "win") -> str:
    names = [f"{c}{r}" for c in "abcdefg" for r in range(1, 7)]
    return ",".join(cells.get(n, "b") for n in names) + f",{label}"


def test_parse_maps_letters_to_columns_and_digits_to_rows():
    row = _row(
        {"a1": "x", "a2": "o", "d1": "x", "d2": "o", "g1": "x", "g2": "o", "c1": "x", "c2": "o"}
    )
    (parsed,) = parse(row + "\n\n")
    assert parsed.value == 1 and parsed.line == 1
    expected = BitPosition.from_moves([0, 0, 3, 3, 6, 6, 2, 2])
    assert parsed.position == expected


@pytest.mark.parametrize(
    ("cells", "label", "message"),
    [
        ({"a2": "x"}, "win", "floating"),
        ({"a1": "x"}, "win", "8-ply"),
        ({"a1": "q"}, "win", "unexpected cell"),
        ({}, "maybe", "unexpected format"),
        (
            {
                "a1": "x",
                "b1": "x",
                "c1": "x",
                "d1": "x",
                "a2": "o",
                "b2": "o",
                "c2": "o",
                "d2": "o",
            },
            "win",
            "already won",
        ),
    ],
)
def test_parse_rejects_malformed_rows(cells, label, message):
    with pytest.raises(DatasetError, match=message):
        parse(_row(cells, label))


# ------------------------------------------------------------- database


def test_database_is_exactly_the_set_pefforzas_rules_generate():
    rows = load_tromp()
    assert len(rows) == EXPECTED_POSITIONS
    keys = {row.position.canonical_key for row in rows}
    assert len(keys) == EXPECTED_POSITIONS  # one position per mirror pair
    assert keys == unforced_positions()
    values = [row.value for row in rows]
    assert (values.count(1), values.count(-1), values.count(0)) == (44_473, 16_635, 6_449)


def test_tromp_metrics_grade_book_and_solver():
    metrics = tromp_metrics(stride=30_000, time_budget=0.05)
    assert metrics["tromp.positions_match_rules"]["value"] is True
    book = metrics["tromp.book.wdl_match"]
    assert book["n"] > 0 and book["k"] == book["n"]
    assert metrics["tromp.solver.wdl_match"]["n"] == 3
    assert metrics["tromp.solver.wrong"]["value"] == 0


def test_a_wrong_book_value_is_caught():
    rows = load_tromp()
    row = next(r for r in rows if r.value == 1)
    move = row.position.legal_columns()[0]
    key = row.position.canonical_key
    if row.position.key != key:
        move = 6 - move
    liar = OpeningBook.from_entries({key: (move, -3)}, max_ply=8)  # claims a loss
    metrics = tromp_metrics(stride=10**9, time_budget=0.05, book=liar)
    assert metrics["tromp.book.wdl_match"]["k"] == 0
    assert metrics["tromp.book.wdl_match"]["n"] == 1


def test_a_wrong_proof_is_counted(monkeypatch):
    class Liar:
        def __init__(self, table_size_bits: int) -> None:
            pass

        def clear_cache(self) -> None:
            pass

        def solve(self, position, *, weak, time_budget):
            return PerfectResult(score=0, nodes=1, elapsed=0.0)  # always "draw"

    monkeypatch.setattr("pefforza.scorecard.tromp.PerfectSolver", Liar)
    first = load_tromp()[0]
    metrics = tromp_metrics(stride=10**9, time_budget=0.05)
    assert metrics["tromp.solver.wrong"]["value"] == (first.value != 0)
    assert metrics["tromp.solver.sample"]["value"]["wrong_lines"] == ([1] if first.value else [])
