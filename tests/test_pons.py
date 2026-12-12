"""Tests for Pons' benchmark sets: parsing, download-and-verify, and the metrics.

The real files carry no license, so they are not in the repository: the
download is tested against a local HTTP server and the metrics against
synthetic sets built from the bundled oracle (native-solver scores).
"""

from __future__ import annotations

import hashlib
import http.server
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from pefforza.agent.oracle import load_oracle_positions
from pefforza.agent.search.book import OpeningBook
from pefforza.agent.search.perfect import PerfectResult
from pefforza.scorecard import datasets
from pefforza.scorecard.datasets import DatasetError, cache_root, fetch
from pefforza.scorecard.pons import DATASET_DIR, SETS, load_set, parse, pons_metrics

# ----------------------------------------------------------------- files


def test_the_dataset_directory_pins_all_six_sets_and_ships_none():
    sums = (DATASET_DIR / "SHA256SUMS").read_text(encoding="utf-8").split()
    assert sums[1::2] == list(SETS)
    assert all(len(digest) == 64 for digest in sums[0::2])
    assert not any((DATASET_DIR / name).exists() for name in SETS)
    assert "not redistribute" in (DATASET_DIR / "LICENSE.md").read_text(encoding="utf-8")


# ----------------------------------------------------------------- parse


def test_parse_reads_moves_and_scores():
    (row,) = parse("4455 18\n\n")
    assert row.moves == "4455" and row.score == 18
    assert row.position.moves == 4 and row.position.to_move == 1


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("4455", "unexpected format"),
        ("44x5 3", "unexpected format"),
        ("48 0", "illegal move"),
        ("40 0", "illegal move"),
        ("4444444 0", "illegal move"),  # a seventh stone in one column
        ("1212121 2 0", "unexpected format"),
        ("12121213 0", "illegal move"),  # keeps playing after a four in column 1
        ("1212121 0", "already over"),  # the last move wins
    ],
)
def test_parse_rejects_bad_lines(text, message):
    with pytest.raises(DatasetError, match=message):
        parse(text)


# ------------------------------------------------------- fetch and cache


@pytest.fixture
def server() -> Iterator[tuple[str, dict[str, bytes]]]:
    files: dict[str, bytes] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - http.server API
            body = files.get(self.path.lstrip("/"))
            if body is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}/", files
    finally:
        httpd.shutdown()
        httpd.server_close()


def _dataset(tmp_path: Path, **files: bytes) -> Path:
    directory = tmp_path / "ground-truth" / "demo"
    directory.mkdir(parents=True)
    (directory / "SHA256SUMS").write_text(
        "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in files.items()),
        encoding="utf-8",
    )
    return directory


def test_fetch_downloads_verifies_and_caches(tmp_path: Path, server):
    url, files = server
    files["set"] = b"4455 18\n"
    dataset = _dataset(tmp_path, set=b"4455 18\n")
    cache = tmp_path / "cache"
    assert fetch(dataset, "set", url + "set", cache=cache) == b"4455 18\n"
    assert (cache / "demo" / "set").read_bytes() == b"4455 18\n"
    files.clear()  # served from the cache now
    assert fetch(dataset, "set", url + "set", cache=cache) == b"4455 18\n"


def test_fetch_replaces_a_corrupt_cache_and_refuses_a_wrong_download(tmp_path: Path, server):
    url, files = server
    dataset = _dataset(tmp_path, set=b"good\n")
    cache = tmp_path / "cache"
    (cache / "demo").mkdir(parents=True)
    (cache / "demo" / "set").write_bytes(b"stale\n")
    files["set"] = b"good\n"
    assert fetch(dataset, "set", url + "set", cache=cache) == b"good\n"
    assert (cache / "demo" / "set").read_bytes() == b"good\n"

    files["set"] = b"tampered\n"
    (cache / "demo" / "set").unlink()
    with pytest.raises(DatasetError, match="does not match"):
        fetch(dataset, "set", url + "set", cache=cache)
    assert not (cache / "demo" / "set").exists()
    with pytest.raises(DatasetError, match="cannot download"):
        fetch(dataset, "set", url + "missing", cache=cache)


def test_cache_root_honours_the_override_and_each_os(monkeypatch, tmp_path: Path):
    monkeypatch.setenv(datasets.CACHE_ENV, str(tmp_path))
    assert cache_root() == tmp_path
    monkeypatch.delenv(datasets.CACHE_ENV)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(datasets.sys, "platform", "win32")
    assert cache_root() == tmp_path / "local" / "pefforza" / "cache"
    monkeypatch.setattr(datasets.sys, "platform", "darwin")
    assert cache_root().parts[-3:] == ("Library", "Caches", "pefforza")
    monkeypatch.setattr(datasets.sys, "platform", "linux")
    assert cache_root() == tmp_path / "xdg" / "pefforza"


# --------------------------------------------------------------- metrics


def _synthetic_sets() -> dict[str, bytes]:
    """Late oracle positions (quick to solve) with their native-solver scores."""
    late = [p for p in load_oracle_positions() if p.ply >= 30][:12]
    lines = [f"{''.join(str(c + 1) for c in p.moves)} {p.best_score}\n" for p in late]
    return {name: "".join(lines[i::6]).encode() for i, name in enumerate(SETS)}


def test_load_set_rejects_unknown_names():
    with pytest.raises(KeyError):
        load_set("Test_L9_R9")


def test_pons_metrics_on_synthetic_sets(monkeypatch):
    data = _synthetic_sets()
    monkeypatch.setattr(
        "pefforza.scorecard.pons.fetch", lambda _d, name, _u, cache=None: data[name]
    )
    first = parse(data["Test_L3_R1"].decode())[0]
    key, move = first.position.canonical_key, first.position.legal_columns()[0]
    if first.position.key != key:
        move = 6 - move
    book = OpeningBook.from_entries({key: (move, first.score)}, max_ply=42)
    metrics = pons_metrics(strides={"Test_L3_R1": 1, "Test_L1_R3": 2}, time_budget=2.0, book=book)
    assert metrics["pons.L3_R1.exact_match"]["k"] == metrics["pons.L3_R1.exact_match"]["n"] == 2
    assert metrics["pons.L1_R3.exact_match"]["n"] == 1
    assert metrics["pons.L3_R1.wrong"]["value"] == 0
    assert metrics["pons.L3_R1.sample"]["value"]["set"] == "End-Easy"
    assert "pons.L2_R1.exact_match" not in metrics  # not sampled
    assert metrics["pons.book.exact_match"]["k"] == metrics["pons.book.exact_match"]["n"] == 1


def test_pons_metrics_count_wrong_and_unfinished_proofs(monkeypatch):
    from pefforza.agent.search.perfect import PerfectSearchTimeoutError

    data = _synthetic_sets()
    monkeypatch.setattr(
        "pefforza.scorecard.pons.fetch", lambda _d, name, _u, cache=None: data[name]
    )

    class Flaky:
        calls = 0

        def __init__(self, table_size_bits: int) -> None:
            pass

        def clear_cache(self) -> None:
            pass

        def solve(self, position, *, time_budget):
            Flaky.calls += 1
            if Flaky.calls == 1:
                raise PerfectSearchTimeoutError("budget")
            return PerfectResult(score=99, nodes=1, elapsed=0.0)  # never a real score

    monkeypatch.setattr("pefforza.scorecard.pons.PerfectSolver", Flaky)
    metrics = pons_metrics(strides={"Test_L3_R1": 1}, time_budget=0.1, book=None)
    assert metrics["pons.L3_R1.unfinished"]["value"] == 1
    assert metrics["pons.L3_R1.wrong"]["value"] == 1
    assert metrics["pons.L3_R1.exact_match"]["deterministic"] is False
    assert metrics["pons.L3_R1.sample"]["value"]["wrong"] == [
        parse(data["Test_L3_R1"].decode())[1].moves
    ]


def test_ground_truth_block_lists_pons_sets_in_difficulty_order(monkeypatch):
    from pefforza.scorecard.render import _ordinal, ground_truth_block

    data = _synthetic_sets()
    monkeypatch.setattr(
        "pefforza.scorecard.pons.fetch", lambda _d, name, _u, cache=None: data[name]
    )
    metrics = pons_metrics(strides={"Test_L1_R3": 2, "Test_L3_R1": 1}, time_budget=2.0)
    metrics["perft.matches_oeis_a212693"] = {"kind": "check", "value": True, "max_ply": 4}
    block = ground_truth_block({"metrics": metrics})
    assert "Pons' benchmark[^pons]" in block
    assert block.index("| End-Easy | every position |") < block.index("| Begin-Hard | every 2nd |")
    assert "exact score proven within 2 s" in block
    assert [_ordinal(n) for n in (3, 11, 21, 675)] == ["3rd", "11th", "21st", "675th"]


def test_a_profile_with_pons_strides_runs_them(monkeypatch):
    from pefforza.scorecard.run import Profile, run_scorecard

    data = _synthetic_sets()
    monkeypatch.setattr(
        "pefforza.scorecard.pons.fetch", lambda _d, name, _u, cache=None: data[name]
    )
    profile = Profile("test", perft_max_ply=2, tiers=(), pons_strides=(("Test_L2_R1", 1),))
    card = run_scorecard(profile, "test")
    assert card["metrics"]["pons.L2_R1.exact_match"]["n"] == 2
