# Search engine

> English only. Panoramica in italiano: [it/components_and_models.md](it/components_and_models.md).

Pefforza keeps a matrix search baseline next to the bitboard engines, and
backs its strongest tier with an exact opening book plus an exact solver.

| Tier | Engine |
|---|---|
| `hard` | `OpeningBook` up to ply 8, then `BitboardSearchAgent`, depth-8 alpha-beta with `evaluate_threats` |
| `impossible` | `OpeningBook` up to ply 17, then `PerfectSolver.solve_root` (~3 s) on the compiled search core |

## Matrix baseline

`pefforza.agent.minimax.MinimaxAgent` is the correctness baseline for the
bitboard engines (and used to back the `impossible` tier with time-budgeted
iterative deepening). Its root alpha-beta handling, mate distance scoring,
and iterative-deepening deadline were corrected before any representation
rewrite.

Important invariants:

- fail-low alpha-beta values are bounds, not exact root ties;
- mate scores are derived from root-relative `ply`, not `self.depth`;
- time-budgeted search publishes only fully completed iterations;
- `SearchResult.elapsed` is total iterative-search wall time.

## Bitboard path

`pefforza.agent.search` backs the public `hard` tier
(`pefforza.agent.difficulty.bitboard_agent`, depth 8) and hosts the exact
solver prototype.

- `BitPosition` uses seven bits per column: six playable cells and one sentinel;
- `BitboardSearchAgent` keeps the legacy heuristic semantics by default but uses
  integer bit operations plus a transposition table. The differential tests in
  `tests/test_bitboard_search.py` pin it to the matrix baseline on a seeded
  random corpus (same score, same best move), with and without the TT, and
  under position mirroring;
- the `hard` tier passes it `evaluate_threats` instead
  (`pefforza/agent/search/heuristic.py`). The legacy heuristic counts threats
  but not their rows, and rows decide most games: the columns fill up in
  pairs, so the first player ends up playing the odd rows and the second
  player the even ones. The new evaluation weighs each side's waiting threats
  by row, plus the stones' cells; `scripts/fit_hard_evaluation.py` fits the
  weights on solver-labelled positions that are in no evaluation set. It costs
  no more time. Searching deeper instead did not help: depth 9 with the legacy
  heuristic kept the value no more often than depth 8, and its slowest
  move took about four times as long;
- up to ply 8, where neither the evaluation nor a depth in reach helps, `hard`
  answers from the opening book, which holds every position that early;
- `PerfectSolver` removes the static heuristic and searches exact terminal
  scores. Phase 2 is complete: move generation uses the pure bit-mask
  formulas (immediate wins, forced replies to single threats, double-threat
  losses, exclusion of moves that open an opponent win), the transposition
  table is symmetry-canonical and fixed-size (packed parallel int arrays,
  replace-always), and move ordering prefers TT hints and moves that create
  the most winning spots. A 12-ply strong solve runs in well under a second
  in pure Python (`PEFFORZA_PURE_PYTHON=1 python scripts/benchmark_search.py`;
  without the variable the script measures the compiled core).

## Exact `impossible` tier and the opening decision (PR5, historical)

The public `impossible` tier is now backed by the exact solver through
`PerfectSolver.solve_root`, an *anytime* root search: root moves are
weak-solved in deterministic order (most winning spots first, center-first
on ties, transposition hint first) under one real time budget (~3s).
The budget bounds the whole move, not only the search: `ExactAgent` sets one
deadline when it is called and hands the solver what is left of the budget
minus `DEADLINE_MARGIN` (50 ms, at most a quarter of the budget), which
covers the board conversion, the book lookup, the fallback choice, the
compiled search checking its clock every 1024 nodes, and scheduler stalls.
Whenever a proof fits the budget the move is game-theoretically optimal.
With `strong` (the default of `ExactAgent` and `exact_agent` on the compiled
search, off on the pure-Python one; opt-in for `PerfectSolver.solve_root`), once Phase 1 proves a win or that all safe moves lose, any remaining move
budget is spent refining the move via bounded null-window searches to find
the fastest win or slowest loss (still returning the proven move if the
deadline expires).
A drawing move counts as proven only once every other root move is refuted.
On timeout a root move already proven to draw is played, but as
`timeout_draw`, not as a proof: an unresolved move might have won, so the
scorecard counts it as an unfinished proof. Without one, the fallback is
the first *not yet refuted* root move - a move
already proven losing is never returned while an unresolved one exists -
and the fallback is *tactically safe*: it avoids an immediate loss whenever
an avoiding move exists. That is a one-ply guarantee, not a game-theoretic
one: a drawish position can still be turned into a forced loss by the
fallback, as long as the loss takes more than one ply to land. Every
fallback is logged at INFO level with the budget, the ply and the column
played, and `ExactAgent.last_decision` records it for the scorecard.

With the pure-Python search (see [the compiled core](#compiled-search-core)
for when that is used), positions below `EXACT_SOLVE_MIN_PLIES` (14) do not
get the full budget: shallow positions almost never fit a weak solve in
Python, so they are only probed with `OPENING_PROBE_BUDGET` (50 ms) -
deliberately not a bypass, because rare shallow positions are provable in
milliseconds and "proven-optimal whenever the proof fits" must hold for
them too. With the compiled core every position gets the full budget.

The benchmark data behind this design, measured on the pure-Python
search before the compiled core existed
(`PEFFORZA_PURE_PYTHON=1 python scripts/benchmark_search.py`, agent-like
config - 3s budget, TT 2^21, sampled ply depths including 13, move
sequences printed per row):

- weak-solve cost is *position-dependent, not monotonic in ply*: one
  13-ply position solved in 0.03s, a 14-ply one needed 9.5s, a 16-ply one
  timed out while an 18-ply one took 3 nodes. No ply floor can bound the
  response time - only the time budget can, which is exactly what
  `solve_root` guarantees;
- the empty board answers via the fallback (center column) within the
  budget, meeting the "interactive from move one" requirement.

Native-backend decision (historical): a compiled solver would push
proven-optimal play into the deep opening, so it stayed on the roadmap
until the exact oracle and the scorecard could measure what the fallback
costs. It is now the [compiled search core](#compiled-search-core).

## Opening book and interleaved proofs (PR8)

PR5 left the opening as the weak spot: with the full 3 s budget, a sample of
game-line positions was proven only 4-56% of the time at plies 8-13 (and the
tier gave those plies a 50 ms probe), and 76-94% at plies 14-17; only from
ply 18 on was every sampled position proven. Two changes close the gap.

**Opening book.** `scripts/build_opening_book.py` enumerates every position
in which the AI is to move up to ply 17 *along the lines it plays itself*:
the AI's move comes from the book, so only the opponent branches. Moves are
strongly optimal (fastest win, slowest loss, else a draw), computed by
Pascal Pons' native solver, with center-first tie-breaking decided in the
canonical orientation so the build is reproducible byte for byte. Both
colors are covered. That alone was 533,468 entries; the book now also holds
every other position up to ply 8 (`--all-ply 8`), 661,396 entries in 1.06 MiB
(`pefforza/agent/data/opening_book.xz`: delta-encoded sorted `uint64` keys,
`int8` moves and scores, xz-compressed). `tests/test_opening_book.py` checks
*closure*: following its own book against arbitrary replies, the AI never
leaves the book before ply 17.

Positions on the AI's own lines:

| ply | AI-to-move positions |
|---:|---:|
| 0-10 | 6,397 |
| 11 | 9,155 |
| 12 | 8,007 |
| 13 | 32,069 |
| 14 | 25,835 |
| 15 | 101,195 |
| 16 | 72,779 |
| 17 | 278,031 |

**Interleaved root proofs.** Past the book, `solve_root` used to prove root
moves one after the other. When the only winning move came last in the
order, the budget ran out proving that the other moves lose. Root moves now
get node allowances that grow 4x per round (starting at 2,000 nodes), so the
cheapest proof surfaces first; aborted searches store nothing in the
transposition table and finished subtrees are reused, so the repeated work
stays bounded. The slowest game-line proof in the oracle set dropped from
9.5 s to 2.9 s when this was written; the 2026-12-11 measurement found one
that takes 4.3-4.5 s (see below). Off-book "random" positions can get slower (one went from
9.7 s to 32.7 s unbudgeted), which only matters when the AI joins a game in
progress; the budget still bounds the response time.

## Compiled search core

Correctness past the book should not depend on how fast the CPU is, so the
search itself is compiled: `pefforza._csolver` (`pefforza/_csolver.c`, a
CPython extension built by `setup.py`) is a line-for-line port of
`PerfectSolver._negamax` and its transposition table - the same move
generation, the same move ordering (a stable sort, transposition hint
first), the same table hashing, packed entries and replacement. With the same table
size it visits exactly the same nodes and returns exactly the same values,
so the Python method stays the readable reference and every difference is a
bug:

- `tests/test_csolver.py` compares scores *and node counts* with the Python
  search on oracle and held-out positions (with a 2^10-entry table, where
  collisions are constant, and with 2^16), and checks the same `analyze` and
  `solve_root` decisions, node limits, deadlines and table access;
- `scripts/check_csolver.py` runs the same comparison against an installed
  package. CI builds wheels on Linux, Windows and macOS and runs it on each;
  the release workflow runs it on every wheel it publishes (CPython
  3.10-3.13; Linux x86_64 and aarch64, Windows x64, macOS arm64 and x86_64).

The table slot is a multiplicative hash of the position key. Up to 0.7.0 it
was the key's low bits, which hold only the leftmost columns (three of them
in a 2^21-entry table): 88% of lookups on the oracle's off-book positions
met another position's entry. With the hash the same positions take about a
quarter of the nodes.

`PerfectSolver(backend="auto")`, the default, uses the extension when it is
importable. The extension is optional at install time: from a source
checkout without a C compiler, `pip install` still succeeds and the engine
uses the Python search (slower; `impossible` then falls back to the 50 ms
opening probe above). `PEFFORZA_PURE_PYTHON=1` forces the Python search -
one CI leg runs the whole test suite that way - and `backend="c"` raises
instead of falling back. The search releases the GIL, so other Python
threads (the voice worker) keep running while it thinks; the GUI and the
physical assistant call the engine on their main loop and wait for its
move, as before. The deadline is checked every 1,024 nodes, and a finished
proof is kept even if it lands just after the deadline.

Because the compiled core gives every off-book position the full budget,
a shallow off-book position (a game joined in progress on a physical
board) can now take up to the full 3 s instead of the 50 ms probe; in a
game the AI plays from the first move such positions do not occur, since
the book covers them.

The scorecard records the backend it ran on (`meta.solver_backend`) and
does not compare timings across backends, as it does not across machines.
`python scripts/check_csolver.py --stride 1` prints both backends' time on
the oracle's positions from ply 22 on.

## Measuring perfect play: the exact oracle

`pefforza/agent/data/oracle_positions.json` holds 686 positions with the
native solver's score for every column (`scripts/build_oracle_set.py`,
seeded): 507 *line* positions from games where the graded side plays
perfectly (the book where it has an answer) and the opponent half perfectly,
half randomly, and 179 *random* positions from two noisy players. Each
position appears once, up to mirroring and move order.

```bash
python -m pefforza.agent.evaluate --oracle --difficulty impossible
```

| `impossible`, line positions | n | value-preserving | exactly optimal |
|---|---:|---:|---:|
| plies 0-11 | 271 | 271 (100%) | 271 (100%) |
| plies 12-17 | 141 | 141 (100%) | 141 (100%) |
| plies 18-25 | 101 | 100 (99.0%) | 73 (72.3%) |
| plies 26-41 | 33 | 33 (100%) | 24 (72.7%) |
| all | 546 | **545 (99.8%)** | 509 (93.2%) |

Measured on the first version of the set, which held 43 repeated positions
(546 line, 183 random), on 2026-12-11 on a Ryzen 5 5600X (Windows 11, Python 3.13), on the
pure-Python search (the [compiled core](#compiled-search-core) proves the
position below in about 7 ms; the README tables give its current figures).
The one miss, `444443333147667773`, is a won position whose proof takes
4.3-4.5 s from a cold transposition table on that machine: the 3 s budget expires and
the fallback (column 6) loses, where column 7 wins. Past the book the result
therefore depends on CPU speed and even on the run: on GitHub's CI
runners, four runs of the same engine code proved this position in time
twice (546/546) and missed it twice (545/546), once on the same CPU model
that had proven it. On the 183 random positions it was value-preserving on
166 to 170 of 183 in five runs on the Ryzen (`--oracle-source random`);
the count varies with how many proofs finish in time. Past the book the solver is weak (win / draw /
loss), so a proven won position stays won but not always by the fastest
route.

The oracle's line positions follow the book wherever it has an answer, so
they mostly measure the book. The held-out set
(`pefforza/agent/data/heldout_positions.json`, `scripts/build_heldout_set.py`)
measures the search instead: 3,000 mid-game positions from plies 12 to 30,
none of which is a book position or one book move after one (nor in the
oracle or the network's training set), with the native solver's score for
every column. The scorecard grades `impossible` on every 3rd of them and
every other tier on all of them; the README's held-out table is generated
from that run, including how many of `impossible`'s proofs ran into the
budget and its slowest move on the compiled core (the README's held-out
section). The pure-Python search, measured before the core existed, ran
into the budget often, which made that sample about 0.3 s per position.
One row alone:

```bash
python -m pefforza.agent.evaluate --oracle --oracle-set heldout --oracle-stride 3 --difficulty impossible
```

## Reproducible benchmark

Run:

```bash
python scripts/benchmark_search.py --depths 6 8 10
```

On the development review environment, the empty-board comparison was:

| depth | matrix | bitboard + TT | speedup |
|---:|---:|---:|---:|
| 6 | 0.104 s | 0.0064 s | ~16x |
| 8 | 0.751 s | 0.0419 s | ~18x |
| 10 | 6.888 s | 0.242 s | ~28x |

These numbers are machine-dependent. The important result is that both engines
returned the same column and score at each tested depth while the bitboard
engine visited fewer nodes and removed most NumPy/window-scanning overhead.
