"""The held-out set and the leakage checks that keep it held out.

``test_bundled_heldout_set_is_held_out`` is the CI leakage check: no
held-out position - up to mirroring - is on the opening book's lines, in the
neural training set or in the oracle, and the set records the very book,
oracle, training set and model bundled now.
"""

from __future__ import annotations

import dataclasses
import lzma
from pathlib import Path

import numpy as np
import pytest

from pefforza.agent.evaluate import main as evaluate_main
from pefforza.agent.oracle import DEFAULT_HELDOUT_PATH, OraclePosition, load_oracle_positions
from pefforza.agent.search import BitPosition
from pefforza.agent.search.book import default_book
from pefforza.constants import COLS
from pefforza.scorecard.heldout import (
    BOOK,
    MODEL,
    ORACLE,
    TEACHER,
    TRAINING_KEYS,
    HeldoutSet,
    current_sources,
    default_heldout,
    find_leakage,
    leakage_metrics,
    load_heldout,
    oracle_training_overlap,
    sha256_file,
)
from pefforza.scorecard.leakage import (
    DEFAULT_TRAINING_KEYS_PATH,
    KeySet,
    canonical_keys_of_boards,
    load_keys,
    on_book_line,
    save_keys,
    training_keys,
)

SHA_A, SHA_B = "a" * 64, "b" * 64


# ------------------------------------------------------------ the bundled set


def test_bundled_heldout_set_is_held_out():
    heldout = default_heldout()
    found = find_leakage(
        heldout,
        book=default_book(),
        training=training_keys(),
        oracle=load_oracle_positions(),
        sources=current_sources(),
    )
    assert found.n == 3000
    assert (found.duplicates, found.book_line, found.training, found.oracle) == (0, 0, 0, 0)
    assert found.stale_records == (), "rebuild it: python scripts/build_heldout_set.py"
    assert found.keys_match_model, "rebuild it: python scripts/build_training_keys.py"
    assert found.clean


def test_bundled_heldout_positions_are_well_formed():
    heldout = load_heldout(DEFAULT_HELDOUT_PATH)
    lo, hi = heldout.generator["min_ply"], heldout.generator["max_ply"]
    for item in heldout.positions:
        assert item.source == "heldout"
        assert lo <= item.ply <= hi
        position = BitPosition.from_moves(item.moves)
        assert not position.previous_player_won and not position.is_full
        for col, score in enumerate(item.scores):
            # A score for exactly the playable columns.
            assert (score is None) == (not position.can_play(col))


def test_training_keys_describe_the_bundled_network():
    keys = training_keys()
    assert len(keys) == 293_062
    assert keys.model_sha256 == current_sources()[MODEL]
    assert keys.source_sha256 == default_heldout().disjoint_from[TEACHER]
    # The keys themselves are recorded too, not only the source they name.
    recorded = default_heldout().disjoint_from[TRAINING_KEYS]
    assert recorded == sha256_file(DEFAULT_TRAINING_KEYS_PATH)


def test_leakage_metrics_on_the_bundled_data():
    metrics = leakage_metrics()
    disjoint = metrics["heldout.disjoint"]
    assert disjoint["value"] is True
    assert disjoint["overlaps"] == {"duplicates": 0, "book_line": 0, "training": 0, "oracle": 0}
    assert disjoint["plies"] == [12, 30]
    assert set(disjoint["sources"]) == {BOOK, ORACLE, TEACHER, TRAINING_KEYS, MODEL}
    # Why `neural` is not graded on the oracle.
    assert metrics["oracle.neural_training_overlap"]["value"] == {
        "line": 301,
        "random": 51,
        "positions": 686,
    }


# ------------------------------------------------------- the checks themselves


def _position(moves: tuple[int, ...]) -> OraclePosition:
    return OraclePosition(moves=moves, scores=(0,) * COLS, source="heldout")


def _heldout(*moves: tuple[int, ...], recorded: dict[str, str] | None = None) -> HeldoutSet:
    return HeldoutSet(
        positions=tuple(_position(m) for m in moves),
        seed=0,
        generator={},
        disjoint_from=dict(recorded or {}),
        excluded={},
    )


def _keys(*moves: tuple[int, ...], model: str = SHA_B) -> KeySet:
    keys = sorted({BitPosition.from_moves(m).canonical_key for m in moves})
    return KeySet(np.array(keys, dtype=np.uint64), SHA_A, model)


def test_find_leakage_catches_every_kind_of_overlap():
    book = default_book()
    assert book is not None
    oracle = load_oracle_positions()
    sources = {BOOK: SHA_A, MODEL: SHA_B}

    def leak(*moves: tuple[int, ...], training: KeySet | None = None):
        heldout = _heldout(*moves, recorded=sources)
        keys = _keys() if training is None else training
        return find_leakage(heldout, book=book, training=keys, oracle=oracle, sources=sources)

    off_book, trained = (p.moves for p in default_heldout().positions[:2])
    assert leak(off_book).clean
    mirror = tuple(COLS - 1 - c for c in off_book)
    assert leak(off_book, mirror).duplicates == 1  # a mirror image is the same position
    entry = book.lookup(BitPosition.empty())
    assert entry is not None
    assert leak(()).book_line == 1  # a book entry
    assert leak((entry.move,)).book_line == 1  # one book move after it
    in_oracle = next(p for p in oracle if p.ply > 20).moves  # past the book
    found = leak(in_oracle)
    assert (found.oracle, found.book_line, found.clean) == (1, 0, False)
    found = leak(trained, training=_keys(trained))
    assert (found.training, found.clean) == (1, False)


def test_find_leakage_flags_stale_records_and_a_retrained_model():
    heldout = _heldout(default_heldout().positions[0].moves, recorded={BOOK: SHA_A, MODEL: SHA_B})
    book = default_book()
    rebuilt_book = {BOOK: SHA_B, MODEL: SHA_B}
    found = find_leakage(heldout, book=book, training=_keys(), oracle=[], sources=rebuilt_book)
    assert found.stale_records == (BOOK,) and not found.clean
    retrained = _keys(model=SHA_A)  # keys of the old model's training set
    found = find_leakage(
        heldout, book=book, training=retrained, oracle=[], sources={BOOK: SHA_A, MODEL: SHA_B}
    )
    assert found.stale_records == () and not found.keys_match_model and not found.clean
    with pytest.raises(RuntimeError, match="opening book"):
        find_leakage(heldout, book=None, training=_keys(), oracle=[], sources={MODEL: SHA_B})


def test_on_book_line():
    book = default_book()
    assert book is not None
    start = BitPosition.empty()
    entry = book.lookup(start)
    assert entry is not None
    assert on_book_line(start, book)
    assert on_book_line(start.played(entry.move), book)
    for item in default_heldout().positions[:200]:
        assert not on_book_line(BitPosition.from_moves(item.moves), book)


def test_on_book_line_sees_the_mirrored_child_of_a_symmetric_entry():
    """Review finding: a symmetric book entry stores one off-center move, so
    the mirror image of its child was not recognised as on the book's line."""
    book = default_book()
    assert book is not None
    child = BitPosition.from_moves([int(c) - 1 for c in "544434433553"])
    mirrored = BitPosition.from_moves([int(c) - 1 for c in "544434433555"])
    assert child.canonical_key == mirrored.canonical_key and child.key != mirrored.key
    parent = BitPosition.from_moves([int(c) - 1 for c in "54443443355"])
    assert parent.key == parent.canonical_key  # symmetric
    assert on_book_line(child, book)
    assert on_book_line(mirrored, book)


def test_oracle_training_overlap_counts_per_source():
    oracle = load_oracle_positions()
    deep = [p for p in oracle if p.source == "line" and p.ply > 20][:2]
    overlap = oracle_training_overlap(oracle, _keys(*(p.moves for p in deep)))
    assert overlap == {"line": 2, "random": 0, "positions": len(oracle)}


# ------------------------------------------------------------------ key sets


def test_canonical_keys_of_boards_match_the_bitboard():
    positions = load_oracle_positions()[::25]
    boards = []
    for item in positions:
        board = item.board()
        if item.to_move == 2:  # teacher boards are from the mover's perspective
            board = np.where(board == 0, 0, 3 - board)
        boards.append(board)
    keys = canonical_keys_of_boards(np.array(boards))
    assert [int(k) for k in keys] == [
        BitPosition.from_moves(p.moves).canonical_key for p in positions
    ]
    with pytest.raises(ValueError, match="boards"):
        canonical_keys_of_boards(np.zeros((2, 7, 6)))


def test_key_set_round_trip(tmp_path: Path):
    path = tmp_path / "keys.xz"
    assert save_keys(path, [5, 3, 3, 1 << 40], source_sha256=SHA_A, model_sha256=SHA_B) == 3
    keys = load_keys(path)
    assert (keys.source_sha256, keys.model_sha256) == (SHA_A, SHA_B)
    assert len(keys) == 3 and 3 in keys and (1 << 40) in keys
    assert 4 not in keys and "3" not in keys
    assert keys.overlap([9, 5, 3]) == [5, 3]
    array = np.array([7, 2, 7], dtype=np.uint64)
    assert save_keys(path, array, source_sha256=SHA_A, model_sha256=SHA_A) == 2
    assert [int(k) for k in load_keys(path).keys] == [2, 7]


@pytest.mark.parametrize("payload", [b"NOTKEYS!" + b"\0" * 80, b"PFZKEYS1" + b"\0" * 10])
def test_corrupt_key_sets_are_rejected(tmp_path: Path, payload: bytes):
    path = tmp_path / "bad.xz"
    path.write_bytes(lzma.compress(payload))
    with pytest.raises(ValueError):
        load_keys(path)


def test_truncated_key_set_is_rejected(tmp_path: Path):
    path = tmp_path / "keys.xz"
    save_keys(path, [1, 2, 3], source_sha256=SHA_A, model_sha256=SHA_B)
    raw = lzma.decompress(path.read_bytes())
    path.write_bytes(lzma.compress(raw[:-8]))
    with pytest.raises(ValueError, match="corrupt"):
        load_keys(path)


@pytest.mark.parametrize("bad", ["", "zz" * 32, "ab" * 31])
def test_save_keys_wants_sha256_digests(tmp_path: Path, bad: str):
    with pytest.raises(ValueError, match="SHA-256"):
        save_keys(tmp_path / "k.xz", [1], source_sha256=bad, model_sha256=SHA_B)


def test_key_set_is_frozen():
    keys = _keys()
    with pytest.raises(dataclasses.FrozenInstanceError):
        keys.source_sha256 = SHA_B  # type: ignore[misc]


# ----------------------------------------------------------------------- CLI


def test_evaluate_grades_the_heldout_set(capsys):
    args = ["--oracle", "--oracle-set", "heldout", "--oracle-stride", "300"]
    assert evaluate_main([*args, "--difficulty", "medium"]) == 0
    assert "Grading medium on 10 held-out positions, every 300..." in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra",
    [
        ["--oracle-set", "heldout", "--oracle-source", "line"],
        ["--oracle-stride", "0"],
    ],
)
def test_evaluate_rejects_bad_oracle_options(extra):
    with pytest.raises(SystemExit) as excinfo:
        evaluate_main(["--oracle", "--difficulty", "medium", *extra])
    assert excinfo.value.code == 2
