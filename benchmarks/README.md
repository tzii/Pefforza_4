# Benchmarks

`scorecard.json` is the committed baseline of every measured claim in this
project. It is produced by

```bash
python -m pefforza.scorecard            # writes scorecard.json
```

on the CI runner (GitHub Actions `ubuntu-latest`, the reference machine:
the acceptance gates must pass there), and never edited by hand.

`hard` is graded in `--jobs` processes (default: every CPU). Its move
depends on the position alone, so the result does not depend on `--jobs`.
Everything that looks at the clock runs one position at a time, with the
workers idle.

## What it measures

Each metric carries its sample size `n`, the count `k`, the rate and a 95%
Wilson interval; `meta` records the command, profile, git commit, machine
(OS, CPU, cores, Python), the search backend (`solver_backend`: `c` for the
compiled core, `python` for the pure-Python search), the SHA-256 of the
bundled data and the commit of the native solver that generated that data.

| Metric | What | Ground truth |
|---|---|---|
| `perft.matches_oeis_a212693` | Legal positions after 0-10 plies | [OEIS A212693](https://oeis.org/A212693) (John Tromp; Edelkamp and Kissmann), counting positions in which the last move won but not expanding them |
| `oracle.<line\|random>.<tier>.value_preserving` | Moves that keep the game-theoretic value (every tier but `neural`, whose network was trained on part of the oracle) | `pefforza/agent/data/oracle_positions.json`, labelled by the native solver |
| `....value_preserving_critical` | The same, only on positions where some legal move loses the value | same |
| `....exactly_optimal` | Moves with the best exact score (fastest win, slowest loss) | same |
| `....misses` | The positions where the tier lost the value | same |
| `oracle.line.impossible.every_move_preserving` | Check: `impossible` kept the value on every game-line position (`k` of `n`) | same |
| `oracle.*.impossible.unfinished_proofs` | Moves where no proof fit the time budget (the tactically-safe fallback) | - |
| `oracle.*.impossible.unfinished_refinements` | Proven results where the clock interrupted the choice of fastest win or slowest loss | - |
| `oracle.*.impossible.decisions` | Moves by source: `book`, `proven`, `fallback`, `safety_net` | - |
| `oracle.*.impossible.latency_p50/p95/p99/max` | Seconds per move | - |
| `oracle.neural_training_overlap` | Oracle positions, per population, that are in the network's training set (why `neural` is not graded on the oracle) | `neural_training_keys.xz` |
| `heldout.disjoint` | No held-out position, up to mirroring, is on the book's lines, in the network's training set or in the oracle; and the set records the book, oracle, training set, its canonical keys and model bundled now | - |
| `heldout.<tier>.value_preserving`, `_critical`, `exactly_optimal`, `misses` | As for the oracle, on the held-out set: every tier, all 3,000 positions (`impossible`: every 3rd); `impossible` also gets `unfinished_proofs`, `decisions` and latency | `pefforza/agent/data/heldout_positions.json`, labelled by the native solver |
| `heldout.<tier>.sample` | Which positions the tier was graded on (`stride`, `of`) | - |
| `tromp.positions_match_rules` | Pefforza's rules generate exactly the database's 67,557 positions (every legal 8-ply position with no win and no forced move, up to mirroring) | John Tromp's 8-ply database, UCI #26 |
| `tromp.book.wdl_match` | Book entries for database positions carry the labelled win/draw/loss | same |
| `tromp.solver.wdl_match` | The exact solver proves the labelled win/draw/loss within the `impossible` move budget, on every 675th position (n = 101) | same |
| `tromp.solver.wrong` | Proofs that contradict the label (any is a bug) | same |
| `tromp.solver.unfinished` | Positions whose proof did not finish within the budget | - |
| `tromp.moves.<tier>.value_preserving`, `misses`, `sample` | Moves that keep the win/draw/loss value on the 12,574 positions before ply 8 that the database can judge: walking back from its labels with the rules alone settles every move, at least one move loses value and neither side can win at once. `impossible` plays all of them, `hard` every 40th; `neural` is left out because its network was trained on some of them | same |
| `tromp.moves.impossible.every_move_preserving` | Check: `impossible` kept the value on every one of them (`k` of `n`) | same |
| `pons.<set>.exact_match` | The exact solver proves the published exact score within the `impossible` move budget; End-Easy, Middle-Easy and Begin-Easy in full (1,000 each), Middle-Medium every 10th, Begin-Medium and Begin-Hard every 20th | Pascal Pons' benchmark sets |
| `pons.<set>.wrong` / `.unfinished` | Proofs that contradict the published score (any is a bug) / that did not finish within the budget | same |
| `pons.<set>.mean_seconds` / `.max_seconds` | Time per position, unfinished ones counted at the budget | - |
| `pons.book.exact_match` | Book entries for benchmark positions carry the published exact score | same |

A rate with no failure also records `failure_upper95`, the exact one-sided
95% upper bound on the failure rate, 1 - 0.05^(1/n) (about 3/n): zero
mistakes in 1,000 positions supports "under 3 in 1,000", in 3,000 "under 1
in 1,000".

The oracle set is generated by this project with the opening book and the
native solver, so it is not independent ground truth. OEIS A212693 and
Tromp's database are: they were computed by other people, long before this
project. Pons' sets were published independently of this project, but by
the author of the solver that generated its book and oracle.

## The held-out set

`pefforza/agent/data/heldout_positions.json` holds 3,000 off-book mid-game
positions (plies 12 to 30) from seeded games between two noisy players,
with the native solver's exact score for every column. No position - up to
mirroring - is a book entry, one book move after a book entry, in the
network's training set or in the oracle. The training set itself
(`teacher.npz`, 308k positions) is too large to commit, so
`pefforza/agent/data/neural_training_keys.xz` keeps its canonical keys with
the SHA-256 of the file and of the model trained on it.

`heldout.disjoint` re-checks all of that on every run, and
`tests/test_heldout.py` on every test run. Both also fail when the book,
the oracle, the model or its training keys change without the held-out set
being rebuilt, because the set records the SHA-256 of each. Rebuild with:

```bash
python scripts/build_training_keys.py --teacher teacher.npz   # after retraining the network
python scripts/build_heldout_set.py --solver path/to/c4solver # after any of the above changes
```

The builder is deterministic: the same arguments and inputs give the same
file, byte for byte.

## External datasets

Each dataset lives in its own directory under
`pefforza/scorecard/ground-truth/`, with a `README.md` (source, license,
citation, how it is used), a `LICENSE.md` notice and a `SHA256SUMS` file.
The scorecard reads data only through `pefforza.scorecard.datasets`, which
refuses a file whose SHA-256 differs from the recorded one.

| Directory | Dataset | License | Shipped in the wheel |
|---|---|---|---|
| `uci-connect-4/` | John Tromp, Connect-4 (1995), UCI #26, [doi:10.24432/C59P43](https://doi.org/10.24432/C59P43) | CC BY 4.0 | yes, unmodified |
| `pons-benchmark/` | Pascal Pons, solver benchmark sets ([test protocol](http://blog.gamesolver.org/solving-connect-four/02-test-protocol/)) | none granted ("© 2019 Pascal Pons") | no: downloaded on first use into a local cache (`$PEFFORZA_CACHE_DIR`, or the OS cache directory) and verified; CI caches it |

## No metric may regress

CI runs the scorecard on every pull request and compares it with this file
(`python -m pefforza.scorecard compare benchmarks/scorecard.json
scorecard.json`, shown in the job summary). Any regression fails the job:

- a check that fails, also a new one or one measured with another profile;
- a deterministic rate whose count drops. A budget fallback makes all move
  rates clock-dependent. An interrupted refinement alone affects only
  `exactly_optimal`, since the game value is already proven.
- a clock-dependent rate below the baseline's 95% interval, a clock-dependent
  count beyond run-to-run noise, or a latency percentile above the
  baseline's 95% interval - judged only when both runs come from the same
  machine (OS, CPU model, core count, Python version) and the same search
  backend;
- a maximum move time above the move budget, on any machine (the search
  stops `DEADLINE_MARGIN`, 50 ms, before the budget ends, so the whole move
  fits it);
- a metric that disappears, unless the new scorecard declares it retired.

A metric is retired only in code: `RETIRED` in `pefforza/scorecard/run.py`
maps a name prefix to the reason, the scorecard records it in
`meta.retired`, and compare lists every retired metric with that reason
instead of failing. The `oracle.*.neural.*` metrics were retired this way:
the network was trained on part of the oracle (`oracle.neural_training_overlap`), so they never
measured a held-out skill; `heldout.neural.*` replaces them.

Latency percentiles carry an exact, distribution-free 95% interval (the
order statistics whose ranks bound the percentile with 95% probability), so
a slowdown must exceed what the baseline's own sample allows. A fixed
tolerance does not work: two CI runs of the same engine code on the same
CPU model (Intel Xeon Platinum 8573C) gave a game-line p99 of 0.308 s and
0.391 s. With 507 moves, a p99 rests on about five of them. The interval
says how little that pins down: its upper bound is the slowest move. With
179 moves a p99 has no upper bound at all, and is shown but cannot fail.

A changed sample size means the dataset changed: it is shown, not judged.

`ubuntu-latest` is not one machine. Four runs with identical engine code
landed on three CPU models (AMD EPYC 7763, AMD EPYC 9V74, Intel Xeon
Platinum 8573C), and `impossible`'s game-line result (on the pure-Python search
and the 546 positions of that time) was 546/546 in two of
them and 545/546 in the other two - once on the same CPU model as a
546/546 run. So a clock-dependent metric is often *not judged*: only the deterministic ones -
every other tier, every check, and `impossible` value preservation whenever no move fell back -
are guaranteed a verdict on every pull request. The game-line result has
its own check, `oracle.line.impossible.every_move_preserving`, so a single
lost value there fails on any machine, whatever the clock did.

## Updating the baseline

When a pull request improves a metric (or changes a dataset):

1. download the `scorecard` artifact of its CI run;
2. commit it as `benchmarks/scorecard.json`;
3. regenerate the README table from it:

   ```bash
   python -m pefforza.scorecard render README.md --scorecard benchmarks/scorecard.json
   ```

CI checks that the README table matches this file (`render --check`), so the
README never shows a number that is not in the scorecard.
