"""Collect every scorecard metric and write ``scorecard.json``."""

from __future__ import annotations

import datetime as dt
import hashlib
import logging
import multiprocessing
import os
import platform
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import Executor, ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pefforza
from pefforza.agent.difficulty import IMPOSSIBLE_TIME_BUDGET, build_opponent
from pefforza.agent.evaluate import Agent
from pefforza.agent.oracle import (
    DEFAULT_HELDOUT_PATH,
    DEFAULT_ORACLE_PATH,
    OraclePosition,
    load_oracle_positions,
)
from pefforza.agent.search.book import DEFAULT_BOOK_PATH
from pefforza.agent.search.perfect import resolve_backend
from pefforza.constants import DEFAULT_MODEL_PATH
from pefforza.scorecard.grading import Grading, grade, instrumented_impossible, latency, rate
from pefforza.scorecard.heldout import default_heldout, leakage_metrics
from pefforza.scorecard.leakage import DEFAULT_TRAINING_KEYS_PATH
from pefforza.scorecard.perft import OEIS_A212693, OEIS_URL, count_positions
from pefforza.scorecard.pons import DATASET_DIR as PONS_DIR
from pefforza.scorecard.pons import pons_metrics
from pefforza.scorecard.tromp import ARCHIVE as TROMP_ARCHIVE
from pefforza.scorecard.tromp import graded_positions, tromp_metrics

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1

# The native solver that generated the bundled opening book and oracle set
# (scripts/native_solver.py). Not a runtime dependency.
NATIVE_SOLVER = {
    "repository": "https://github.com/PascalPons/connect4",
    "commit": "d6ba50d8aaf2308c769d9bf2abd42d90f34baf41",
    "license": "AGPL-3.0",
    "role": "generated the bundled opening book and oracle set",
}

# `neural` is not graded on the oracle: its network was trained on part of
# it. It is graded on the held-out set with the other tiers.
ORACLE_TIERS = ("impossible", "hard", "medium", "easy")
SOURCES = ("line", "random")

# Tiers graded in worker processes. Only a tier whose move depends on nothing
# but the position qualifies: not on the clock (`impossible`), and not on the
# positions it played before. `hard` searches to a fixed depth, and its table
# only saves work, so grading it in pieces gives the same moves. Nothing timed
# runs at the same time: the scorecard waits for the workers.
PARALLEL_TIERS = ("hard",)
# Positions per task: enough to share a search table, few enough to balance.
PARALLEL_CHUNK = 50

# Populations on which the tier must keep the game value on every move
# (AGENTS.md: changes to the search or the book keep `impossible` at 100% on
# the oracle's game lines), and the openings John Tromp's database can judge,
# which the book answers. Each gets a check, which compare judges on any
# machine and whatever the clock did; the rate alone is not judged across
# machines once a move depended on the clock.
EVERY_MOVE_PRESERVING = ("oracle.line.impossible", "tromp.moves.impossible")

# Metrics this scorecard no longer produces, by name prefix, and why. Compare
# reports their disappearance as "retired" with the reason, not as a
# regression; removing any other metric still fails.
RETIRED = {
    "oracle.line.neural.": (
        "not held out: the network was trained on part of the oracle; "
        "neural is graded on the held-out set (heldout.neural.*)"
    ),
    "oracle.random.neural.": (
        "not held out: the network was trained on part of the oracle; "
        "neural is graded on the held-out set (heldout.neural.*)"
    ),
}


@dataclass(frozen=True)
class Profile:
    """How much of each dataset a run covers."""

    name: str
    perft_max_ply: int
    tiers: tuple[str, ...]  # graded on the oracle
    oracle_stride: int = 1  # grade every n-th oracle position of each source
    impossible_budget: float = IMPOSSIBLE_TIME_BUDGET
    # Solve every n-th position of Tromp's database (None: skip the database).
    tromp_stride: int | None = None
    # Grade each named tier's moves on every n-th earlier position whose moves
    # that database can judge (empty: skip them).
    tromp_move_strides: tuple[tuple[str, int], ...] = ()
    # Solve every n-th position of each named Pons set (empty: skip them, and
    # skip the download they need).
    pons_strides: tuple[tuple[str, int], ...] = ()
    # Grade each named tier on every n-th held-out position (empty: skip the
    # held-out set and its leakage check).
    heldout_strides: tuple[tuple[str, int], ...] = ()


# Pons' easy sets are solved in full; the harder ones are sampled so the
# unfinished proofs (3 s each) keep the run within minutes.
FULL_PONS_STRIDES = (
    ("Test_L3_R1", 1),
    ("Test_L2_R1", 1),
    ("Test_L1_R1", 1),
    ("Test_L2_R2", 10),
    ("Test_L1_R2", 20),
    ("Test_L1_R3", 20),
)

# `impossible` takes about 0.3 s per held-out position, so it gets every 3rd
# (1,000 positions, about 5 minutes); the other tiers get all of them.
FULL_HELDOUT_STRIDES = (
    ("impossible", 3),
    ("neural", 1),
    ("hard", 1),
    ("medium", 1),
    ("easy", 1),
)

# `impossible` answers these from its book in under a millisecond, so it gets
# all of them; `hard` searches for about 0.15 s each. `neural` is left out: its
# network was trained on some of these positions.
FULL_TROMP_MOVE_STRIDES = (("impossible", 1), ("hard", 40))


PROFILES: dict[str, Profile] = {
    # Every tier as shipped; CI runs this on every pull request. The exact
    # solver gets 101 of Tromp's 67,557 positions (every 675th) at the
    # impossible move budget, which bounds the run to a few minutes.
    "full": Profile(
        "full",
        perft_max_ply=10,
        tiers=ORACLE_TIERS,
        tromp_stride=675,
        tromp_move_strides=FULL_TROMP_MOVE_STRIDES,
        pons_strides=FULL_PONS_STRIDES,
        heldout_strides=FULL_HELDOUT_STRIDES,
    ),
    # A few seconds, for tests of the scorecard itself; not comparable.
    "smoke": Profile(
        "smoke",
        perft_max_ply=6,
        tiers=("impossible", "medium"),
        oracle_stride=40,
        impossible_budget=0.2,
        tromp_stride=20_000,
        tromp_move_strides=(("impossible", 100),),
        heldout_strides=(("impossible", 300), ("medium", 30)),
    ),
}


def _sha256(path: Path, *, text: bool = False) -> str:
    """SHA-256 of a file; ``text`` files are hashed in their repository (LF) form.

    Git checks text files out with CRLF on Windows, so hashing the raw bytes
    would give a different digest on each OS for the same commit.
    """
    data = path.read_bytes()
    if text:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _cpu_model() -> str:
    # `sys.platform` (not `platform.system()`) so that mypy, checking for one
    # platform at a time, skips the branches that cannot run there.
    model = ""
    try:
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as key:
                model = str(winreg.QueryValueEx(key, "ProcessorNameString")[0])
        elif sys.platform == "darwin":
            model = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            ).stdout
        else:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    model = line.split(":", 1)[1]
                    break
    except Exception as exc:  # pragma: no cover - platform-specific probing
        logger.debug("CPU model probe failed: %s", exc)
    return model.strip() or platform.processor() or "unknown"


def machine_info() -> dict[str, object]:
    cpu = _cpu_model()
    info: dict[str, object] = {
        "os": platform.system(),
        "os_release": platform.release(),
        "arch": platform.machine(),
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "ci": os.environ.get("GITHUB_ACTIONS") == "true",
    }
    py = ".".join(platform.python_version_tuple()[:2])
    info["fingerprint"] = f"{info['os']}|{cpu}|{info['cpu_count']}|py{py}"
    return info


def git_info() -> dict[str, object]:
    """Commit of the source tree, when running from a git checkout."""
    root = Path(pefforza.__file__).resolve().parent.parent
    if not (root / ".git").exists():
        return {"sha": None, "dirty": None}
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:  # pragma: no cover
        logger.warning("git metadata unavailable: %s", exc)
        return {"sha": None, "dirty": None}
    return {"sha": sha, "dirty": bool(status.strip())}


def _perft_metrics(max_ply: int) -> dict[str, dict[str, object]]:
    counts = count_positions(max_ply)
    expected = list(OEIS_A212693[: max_ply + 1])
    return {
        "perft.matches_oeis_a212693": {
            "kind": "check",
            "value": counts == expected,
            "max_ply": max_ply,
            "counts": counts,
            "expected": expected,
            "source": OEIS_URL,
        }
    }


def _agent(tier: str, profile: Profile) -> Agent:
    if tier == "impossible":
        return instrumented_impossible(profile.impossible_budget)
    # Strict: a missing or broken checkpoint fails the run rather than
    # grading the heuristic under the name `neural`.
    return build_opponent(tier, seed=0, strict=True)


@contextmanager
def _worker_pool(jobs: int) -> Iterator[Executor | None]:
    """Worker processes for ``PARALLEL_TIERS``, or None to grade in this process.

    Workers start on the first task and are spawned, not forked: a fork would
    copy this process's threads' locks (PyTorch, OpenCV) in whatever state.
    """
    if jobs < 1:
        raise ValueError("jobs must be >= 1")
    if jobs == 1:
        yield None
        return
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        yield pool


def _grade_chunk(tier: str, positions: list[OraclePosition]) -> Grading:
    return grade(build_opponent(tier, seed=0, strict=True), positions)


def _grade_parallel(pool: Executor, tier: str, positions: list[OraclePosition]) -> Grading:
    """``grade`` in pieces of ``PARALLEL_CHUNK``, joined in the order of ``positions``."""
    chunks = [positions[i : i + PARALLEL_CHUNK] for i in range(0, len(positions), PARALLEL_CHUNK)]
    parts = pool.map(_grade_chunk, [tier] * len(chunks), chunks)
    return Grading(tuple(move for part in parts for move in part.moves))


def _graded_metrics(
    prefix: str,
    tier: str,
    positions: list[OraclePosition],
    profile: Profile,
    pool: Executor | None = None,
) -> dict[str, dict[str, object]]:
    start = time.perf_counter()
    if pool is not None and tier in PARALLEL_TIERS:
        graded: Grading = _grade_parallel(pool, tier, positions)
    else:
        # A fresh agent per population matches one `evaluate --oracle` run.
        graded = grade(_agent(tier, profile), positions)
    logger.info("%-26s %4d positions in %.1fs", prefix, graded.n, time.perf_counter() - start)
    sources = graded.sources()
    fallbacks = sources.get("fallback", 0)
    # The proof fixes game value even if the clock cuts short distance refinement.
    unfinished_refinements = sum(m.refinement_timed_out for m in graded.moves)
    deterministic = fallbacks == 0
    critical = [m for m in graded.moves if m.critical]
    metrics: dict[str, dict[str, object]] = {
        f"{prefix}.value_preserving": rate(
            sum(m.preserving for m in graded.moves), graded.n, deterministic=deterministic
        ),
        f"{prefix}.value_preserving_critical": rate(
            sum(m.preserving for m in critical), len(critical), deterministic=deterministic
        ),
        f"{prefix}.exactly_optimal": rate(
            sum(m.optimal for m in graded.moves),
            graded.n,
            deterministic=deterministic and not unfinished_refinements,
        ),
        f"{prefix}.misses": {"kind": "info", "value": graded.misses()},
    }
    if prefix in EVERY_MOVE_PRESERVING:
        kept = sum(m.preserving for m in graded.moves)
        metrics[f"{prefix}.every_move_preserving"] = {
            "kind": "check",
            "value": graded.n > 0 and kept == graded.n,
            "k": kept,
            "n": graded.n,
        }
    if tier == "impossible":
        metrics[f"{prefix}.unfinished_refinements"] = {
            "kind": "count",
            "value": unfinished_refinements,
            "better": "lower",
            "deterministic": False,
        }
        metrics[f"{prefix}.unfinished_proofs"] = {
            "kind": "count",
            "value": fallbacks,
            "better": "lower",
            "deterministic": False,
        }
        metrics[f"{prefix}.decisions"] = {"kind": "info", "value": sources}
        seconds = [m.seconds for m in graded.moves]
        for name, metric in latency(seconds, budget=profile.impossible_budget).items():
            metrics[f"{prefix}.{name}"] = metric
    return metrics


def _oracle_metrics(profile: Profile, pool: Executor | None = None) -> dict[str, dict[str, object]]:
    everything = load_oracle_positions()
    metrics: dict[str, dict[str, object]] = {}
    for tier in profile.tiers:
        for source in SOURCES:
            positions = [p for p in everything if p.source == source][:: profile.oracle_stride]
            metrics.update(
                _graded_metrics(f"oracle.{source}.{tier}", tier, positions, profile, pool)
            )
    return metrics


def _heldout_metrics(
    profile: Profile, pool: Executor | None = None
) -> dict[str, dict[str, object]]:
    heldout = default_heldout()
    metrics = leakage_metrics(heldout)
    for tier, stride in profile.heldout_strides:
        positions = list(heldout.positions[::stride])
        metrics.update(_graded_metrics(f"heldout.{tier}", tier, positions, profile, pool))
        metrics[f"heldout.{tier}.sample"] = {
            "kind": "info",
            "value": {"stride": stride, "of": len(heldout.positions)},
        }
    return metrics


def _tromp_move_metrics(
    profile: Profile, pool: Executor | None = None
) -> dict[str, dict[str, object]]:
    """The tiers' opening moves, judged by Tromp's database (``graded_positions``)."""
    everything = graded_positions()
    metrics: dict[str, dict[str, object]] = {}
    for tier, stride in profile.tromp_move_strides:
        prefix = f"tromp.moves.{tier}"
        graded = _graded_metrics(prefix, tier, list(everything[::stride]), profile, pool)
        # Every position is critical, win/draw/loss labels cannot tell the
        # fastest win from a slower one, and percentiles of sub-millisecond
        # book lookups would be judged on timer noise (the maximum stays).
        for name in (
            "value_preserving_critical",
            "exactly_optimal",
            "unfinished_refinements",
            "latency_p50",
            "latency_p95",
            "latency_p99",
        ):
            graded.pop(f"{prefix}.{name}", None)
        metrics.update(graded)
        metrics[f"{prefix}.sample"] = {
            "kind": "info",
            "value": {"stride": stride, "of": len(everything)},
        }
    return metrics


def run_scorecard(profile: Profile, command: str, *, jobs: int = 1) -> dict[str, Any]:
    """Every metric of ``profile``; ``jobs`` processes grade ``PARALLEL_TIERS``."""
    started = dt.datetime.now(dt.timezone.utc)
    clock = time.perf_counter()
    metrics: dict[str, dict[str, object]] = {}
    with _worker_pool(jobs) as pool:
        metrics.update(_perft_metrics(profile.perft_max_ply))
        metrics.update(_oracle_metrics(profile, pool))
        if profile.tromp_stride is not None:
            metrics.update(
                tromp_metrics(stride=profile.tromp_stride, time_budget=profile.impossible_budget)
            )
        if profile.tromp_move_strides:
            metrics.update(_tromp_move_metrics(profile, pool))
        if profile.pons_strides:
            metrics.update(
                pons_metrics(
                    strides=dict(profile.pons_strides), time_budget=profile.impossible_budget
                )
            )
        if profile.heldout_strides:
            metrics.update(_heldout_metrics(profile, pool))
    return {
        "schema": SCHEMA_VERSION,
        "meta": {
            "command": command,
            "profile": profile.name,
            "impossible_time_budget": profile.impossible_budget,
            "pefforza_version": pefforza.__version__,
            "git": git_info(),
            "machine": machine_info(),
            "started_utc": started.isoformat(timespec="seconds"),
            "duration_seconds": round(time.perf_counter() - clock, 1),
            "jobs": jobs,
            # "c" (compiled core) or "python"; timings from different backends
            # are not comparable, like timings from different machines.
            "solver_backend": resolve_backend("auto"),
            "native_solver": NATIVE_SOLVER,
            "retired": RETIRED,
            "data": {
                "oracle_positions.json": _sha256(DEFAULT_ORACLE_PATH, text=True),
                "heldout_positions.json": _sha256(DEFAULT_HELDOUT_PATH, text=True),
                "neural_training_keys.xz": _sha256(DEFAULT_TRAINING_KEYS_PATH),
                "opening_book.xz": _sha256(DEFAULT_BOOK_PATH),
                "notebook_model.zip": _sha256(Path(DEFAULT_MODEL_PATH)),
                "uci-connect-4/connect+4.zip": _sha256(TROMP_ARCHIVE),
                "pons-benchmark/SHA256SUMS": _sha256(PONS_DIR / "SHA256SUMS", text=True),
            },
        },
        "metrics": metrics,
    }


__all__ = [
    "EVERY_MOVE_PRESERVING",
    "NATIVE_SOLVER",
    "ORACLE_TIERS",
    "PARALLEL_TIERS",
    "PROFILES",
    "RETIRED",
    "Profile",
    "SCHEMA_VERSION",
    "git_info",
    "machine_info",
    "run_scorecard",
]
