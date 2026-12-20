"""Generate the held-out evaluation set (``pefforza/agent/data/heldout_positions.json``).

Off-book mid-game positions, each with the exact score of every column from
Pascal Pons' native solver (see ``scripts/native_solver.py``), disjoint - by
canonical key, so a mirror image counts as the same position - from:

* the opening book's lines: positions in the book, and positions one book
  move after them (``pefforza.scorecard.leakage.on_book_line``);
* the neural tier's training set (``pefforza/agent/data/neural_training_keys.xz``);
* the oracle set (``pefforza/agent/data/oracle_positions.json``).

Positions come from seeded games in which each side plays the solver's best
move with probability ``--p-best`` and a uniformly random legal move
otherwise. From each game, at most ``--per-game`` of the eligible positions
between plies ``--min-ply`` and ``--max-ply`` are kept, chosen at random,
so no single game dominates. Games are played in parallel but every random
choice is seeded per game and applied in game order, so the output depends
only on the arguments.

To compare a candidate network with the bundled one, build a separate set
that is also disjoint from the candidate's training set, so neither model
is graded on positions it learned from::

    python scripts/build_training_keys.py --teacher candidate.npz \
        --model candidate.zip --out candidate_keys.xz
    python scripts/build_heldout_set.py --solver path/to/c4solver \
        --extra-training-keys candidate_keys.xz --out candidate_heldout.json

Usage::

    python scripts/build_heldout_set.py --solver path/to/c4solver
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from native_solver import INVALID, NativeSolver, moves_to_text  # noqa: E402

from pefforza.agent.oracle import DEFAULT_HELDOUT_PATH, load_oracle_positions  # noqa: E402
from pefforza.agent.search.bitboard import MOVE_ORDER, BitPosition  # noqa: E402
from pefforza.agent.search.book import DEFAULT_BOOK_PATH, OpeningBook  # noqa: E402
from pefforza.scorecard.heldout import MODEL, current_sources  # noqa: E402
from pefforza.scorecard.leakage import (  # noqa: E402
    DEFAULT_TRAINING_KEYS_PATH,
    load_keys,
    on_book_line,
)

NATIVE_SOLVER_COMMIT = "d6ba50d8aaf2308c769d9bf2abd42d90f34baf41"

_solver: NativeSolver | None = None


def _init_worker(binary: str) -> None:
    global _solver
    _solver = NativeSolver(binary)


def _play(job: tuple[int, float, int, int]) -> list[tuple[str, list[int]]]:
    """One seeded game; every position in the ply window with its column scores."""
    seed, p_best, min_ply, max_ply = job
    assert _solver is not None
    rng = random.Random(seed)
    moves: list[int] = []
    pos = BitPosition.empty()
    window: list[tuple[str, list[int]]] = []
    while not pos.is_full and pos.moves <= max_ply:
        scores = _solver.analyze(moves)
        if pos.moves >= min_ply:
            window.append((moves_to_text(moves), scores))
        legal = [c for c in range(7) if scores[c] != INVALID]
        if rng.random() < p_best:
            top = max(scores[c] for c in legal)
            col = next(c for c in MOVE_ORDER if scores[c] == top)
        else:
            col = rng.choice(legal)
        pos = pos.played(col)
        moves.append(col)
        if pos.previous_player_won:
            break
    return window


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--solver", required=True, help="Path to Pons' c4solver binary.")
    p.add_argument("--positions", type=int, default=3000)
    p.add_argument("--p-best", type=float, default=0.6)
    p.add_argument("--min-ply", type=int, default=12)
    p.add_argument("--max-ply", type=int, default=30)
    p.add_argument("--per-game", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261211)
    p.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    p.add_argument(
        "--extra-training-keys",
        type=Path,
        action="append",
        default=[],
        help="Also exclude this training set (keys from build_training_keys.py --out), "
        "e.g. a candidate model's; repeatable. Use with --out: the bundled set stays "
        "disjoint from the bundled model only.",
    )
    p.add_argument("--out", type=Path, default=DEFAULT_HELDOUT_PATH)
    args = p.parse_args(argv)

    book = OpeningBook.load(DEFAULT_BOOK_PATH)
    training = load_keys(DEFAULT_TRAINING_KEYS_PATH)
    sources = current_sources(training)
    if training.model_sha256 != sources[MODEL]:
        p.error(
            "neural_training_keys.xz describes another model; regenerate it with "
            "scripts/build_training_keys.py first"
        )
    extra = {path.name: load_keys(path) for path in args.extra_training_keys}
    if extra and args.out.resolve() == Path(DEFAULT_HELDOUT_PATH).resolve():
        p.error("--extra-training-keys builds a comparison set: write it elsewhere with --out")
    oracle = {BitPosition.from_moves(o.moves).canonical_key for o in load_oracle_positions()}
    chosen: set[int] = set()
    positions: list[dict] = []
    excluded = {"book_line": 0, "training": 0, "oracle": 0, "duplicate": 0}

    def eligible(text: str) -> bool:
        pos = BitPosition.from_moves(int(c) - 1 for c in text)
        key = pos.canonical_key
        for reason, hit in (
            ("duplicate", key in chosen),
            ("oracle", key in oracle),
            ("training", key in training or any(key in keys for keys in extra.values())),
            ("book_line", on_book_line(pos, book)),
        ):
            if hit:
                excluded[reason] += 1
                return False
        return True

    games = 0
    batch = 200
    with mp.Pool(args.workers, initializer=_init_worker, initargs=(args.solver,)) as pool:
        while len(positions) < args.positions:
            jobs = [
                (args.seed * 1_000_003 + games + i, args.p_best, args.min_ply, args.max_ply)
                for i in range(batch)
            ]
            for offset, window in enumerate(pool.imap(_play, jobs)):
                game = games + offset
                candidates = [(text, scores) for text, scores in window if eligible(text)]
                picker = random.Random(args.seed * 7_919 + game)
                for text, scores in picker.sample(candidates, min(args.per_game, len(candidates))):
                    if len(positions) >= args.positions:
                        break
                    key = BitPosition.from_moves(int(c) - 1 for c in text).canonical_key
                    chosen.add(key)
                    positions.append(
                        {
                            "moves": text,
                            "scores": [None if s == INVALID else s for s in scores],
                            "source": "heldout",
                        }
                    )
            games += batch
            print(f"{games:>6} games, {len(positions):>5} positions", flush=True)

    positions.sort(key=lambda item: (len(item["moves"]), item["moves"]))
    payload = {
        "description": (
            "Held-out mid-game positions: exact scores of every column (null = full) "
            "for the side to move; columns are 1-based in 'moves'. Disjoint by "
            "canonical key from the opening book's lines, the neural training set "
            "(teacher.npz, used to train notebook_model.zip) and the oracle set, as "
            "recorded by SHA-256 in 'disjoint_from'. Generated by "
            "scripts/build_heldout_set.py with Pascal Pons' solver."
        ),
        "seed": args.seed,
        "generator": {
            "p_best": args.p_best,
            "min_ply": args.min_ply,
            "max_ply": args.max_ply,
            "per_game": args.per_game,
            "games": games,
            "native_solver_commit": NATIVE_SOLVER_COMMIT,
        },
        "disjoint_from": sources,
        # Further training sets (candidate models), by file name.
        "also_disjoint_from": {
            name: {"teacher_sha256": keys.source_sha256, "model_sha256": keys.model_sha256}
            for name, keys in extra.items()
        },
        "excluded_candidates": excluded,
        "positions": positions,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # One position per line keeps regenerated sets reviewable as diffs.
    head = json.dumps({k: v for k, v in payload.items() if k != "positions"})[:-1]
    body = ",\n".join(json.dumps(item, separators=(",", ":")) for item in positions)
    args.out.write_text(f'{head}, "positions": [\n{body}\n]}}\n', encoding="utf-8")
    print(f"wrote {len(positions)} positions from {games} games to {args.out}; excluded {excluded}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
