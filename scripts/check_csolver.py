"""Check an installed pefforza's compiled solver against its pure-Python search.

Release and CI jobs install each built wheel with ``--no-deps`` plus NumPy
(the search needs nothing else) and run this script outside the checkout.
It fails unless ``pefforza._csolver`` is importable and, on a sample of the
bundled oracle positions, returns the same scores after visiting the same
number of nodes as the Python reference.

Usage::

    python scripts/check_csolver.py [--stride 12]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pefforza
from pefforza.agent.search.bitboard import BitPosition
from pefforza.agent.search.book import DEFAULT_BOOK_PATH
from pefforza.agent.search.perfect import PerfectSolver, c_solver_available

ORACLE_PATH = DEFAULT_BOOK_PATH.with_name("oracle_positions.json")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stride", type=int, default=12, help="Check every n-th position.")
    p.add_argument("--min-ply", type=int, default=22)
    args = p.parse_args(argv)

    print(f"pefforza {pefforza.__version__} from {Path(pefforza.__file__).parent}")
    if not c_solver_available():
        print("FAIL: pefforza._csolver is not importable")
        return 1
    data = json.loads(ORACLE_PATH.read_text(encoding="utf-8"))
    positions = []
    for item in data["positions"]:
        pos = BitPosition.from_moves(int(c) - 1 for c in item["moves"])
        if pos.moves >= args.min_ply and not pos.previous_player_won:
            positions.append(pos)
    positions = positions[:: args.stride]

    mismatches = 0
    nodes = 0
    seconds = {"python": 0.0, "c": 0.0}
    for pos in positions:
        results = {}
        for backend in ("python", "c"):
            solver = PerfectSolver(16, backend=backend)  # type: ignore[arg-type]
            start = time.perf_counter()
            results[backend] = [solver.solve(pos, weak=weak) for weak in (True, False)]
            seconds[backend] += time.perf_counter() - start
        expected = [(r.score, r.nodes) for r in results["python"]]
        got = [(r.score, r.nodes) for r in results["c"]]
        nodes += sum(n for _, n in expected)
        if got != expected:
            mismatches += 1
            print(f"MISMATCH at {pos}: python {expected}, c {got}")
    print(
        f"{len(positions)} positions, {nodes} nodes, {mismatches} mismatches; "
        f"python {seconds['python']:.2f} s, c {seconds['c']:.3f} s"
    )
    return 1 if mismatches or not positions else 0


if __name__ == "__main__":
    sys.exit(main())
