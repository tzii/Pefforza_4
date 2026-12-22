"""Fit the weights of the ``hard`` tier's evaluation (``pefforza.agent.search.heuristic``).

Plays seeded noisy games, scores their positions with Pascal Pons' native
solver (see ``scripts/native_solver.py``) and fits a logistic regression that
predicts the game's value from the features of
:func:`pefforza.agent.search.heuristic.threat_features`. Positions in any
evaluation set - oracle, held-out, Tromp's openings - are left out, so those
sets stay a fair test. One game in three is not fitted either, and the
script reports the accuracy on it.

Prints the three weight tables to paste into ``heuristic.py``. Deterministic:
the same arguments give the same tables.

Usage::

    python scripts/fit_hard_evaluation.py --solver path/to/c4solver
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_heldout_set import _init_worker, _play  # noqa: E402
from native_solver import INVALID  # noqa: E402

from pefforza.agent.oracle import DEFAULT_HELDOUT_PATH, load_oracle_positions  # noqa: E402
from pefforza.agent.search.bitboard import BitPosition  # noqa: E402
from pefforza.agent.search.heuristic import WEIGHT_SCALE, threat_features  # noqa: E402
from pefforza.constants import COLS, ROWS  # noqa: E402
from pefforza.scorecard.tromp import graded_positions  # noqa: E402

P_BEST = (0.5, 0.7, 0.9)  # how often the players of a game find the best move
MIN_PLY, MAX_PLY = 6, 30
PER_GAME = 3
L2 = 1e-3


def _sign(score: int) -> int:
    return (score > 0) - (score < 0)


def labelled_positions(solver: str, games: int, seed: int, workers: int):
    """``(game, moves, column scores)``, only where some move loses value."""
    excluded = {
        BitPosition.from_moves(p.moves).canonical_key
        for group in (
            load_oracle_positions(),
            load_oracle_positions(DEFAULT_HELDOUT_PATH),
            graded_positions(),
        )
        for p in group
    }
    jobs = [(seed + i, P_BEST[i % len(P_BEST)], MIN_PLY, MAX_PLY) for i in range(games)]
    seen: set[int] = set()
    with mp.Pool(workers, initializer=_init_worker, initargs=(solver,)) as pool:
        for game, window in enumerate(pool.imap(_play, jobs, chunksize=5)):
            candidates = []
            for text, scores in window:
                moves = [int(c) - 1 for c in text]
                key = BitPosition.from_moves(moves).canonical_key
                values = {_sign(s) for s in scores if s != INVALID}
                if key not in excluded and key not in seen and len(values) > 1:
                    candidates.append((key, moves, scores))
            rng = random.Random(game)
            for key, moves, scores in rng.sample(candidates, min(PER_GAME, len(candidates))):
                seen.add(key)
                yield game, moves, scores


def fit(x: np.ndarray, y: np.ndarray, l2: float = L2) -> np.ndarray:
    """L2-regularized logistic regression by Newton's method."""
    w = np.zeros(x.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-(x @ w)))
        gradient = x.T @ (p - y) / len(y) + 2 * l2 * w
        hessian = (x.T * (p * (1 - p))) @ x / len(y) + 2 * l2 * np.eye(len(w))
        step = np.linalg.solve(hessian, gradient)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return w


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--solver", required=True, help="Path to Pons' c4solver binary.")
    p.add_argument("--games", type=int, default=1500)
    p.add_argument("--seed", type=int, default=987_000_000)
    p.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    args = p.parse_args(argv)

    rows, values, games = [], [], []
    for game, moves, scores in labelled_positions(args.solver, args.games, args.seed, args.workers):
        position = BitPosition.from_moves(moves)
        for col, score in enumerate(scores):
            if score == INVALID:
                continue
            child = position.played(col)
            if child.previous_player_won or child.winning_moves_mask():
                continue  # settled by the rules; the evaluation is not asked
            value = -_sign(score) * (1 if child.moves % 2 == 0 else -1)
            rows.append(threat_features(child))
            values.append((value + 1) / 2)  # 1 first player wins, 0.5 draw, 0 loses
            games.append(game)
    x, y, fitted = np.array(rows, float), np.array(values), np.array(games) % 3 != 0
    weights = fit(x[fitted], y[fitted])
    decided = ~fitted & (y != 0.5)
    accuracy = ((x[decided] @ weights > 0) == (y[decided] > 0.5)).mean()
    print(
        f"{len(y)} positions, {fitted.sum()} fitted; winner predicted on the rest: {accuracy:.1%}"
    )

    scaled = [round(float(w) * WEIGHT_SCALE) for w in weights]
    half = (COLS + 1) // 2
    print("CELL_WEIGHTS = (")
    for col in range(half):
        print(f"    {tuple(scaled[col * ROWS : (col + 1) * ROWS])},")
    print(")")
    rest = scaled[half * ROWS :]
    print(f"FIRST_THREAT_WEIGHTS = {tuple(rest[:ROWS])}")
    print(f"SECOND_THREAT_WEIGHTS = {tuple(rest[ROWS : 2 * ROWS])}")
    print(f"BIAS, TO_MOVE_WEIGHT = {tuple(rest[2 * ROWS :])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
