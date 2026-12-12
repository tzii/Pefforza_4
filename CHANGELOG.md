# Changelog

All notable changes to Pefforza are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/). Releases are tagged `vX.Y.Z`;
pushing a tag publishes to PyPI (see [Releasing](CONTRIBUTING.md#releasing)).

## [Unreleased]

### Added

- **Scorecard** (`python -m pefforza.scorecard`): writes `scorecard.json`
  with every measured claim - perft against OEIS A212693, every tier on the
  oracle with sample sizes and 95% Wilson intervals, the positions each tier
  gets wrong, and for `impossible` the source of every move (book, proof,
  budget fallback, safety net) and latency percentiles - plus the command,
  git commit, machine and data checksums. `compare` fails on any
  regression, `render` generates the README strength table. CI runs it on
  every pull request against the committed `benchmarks/scorecard.json`.
- `ExactAgent` (behind the `impossible` tier) records how it chose its last
  move (`last_decision`).
- **Ground truth from outside the project.** John Tromp's 8-ply Connect-4
  database (UCI Machine Learning Repository #26, 67,557 positions,
  CC BY 4.0) ships unmodified in `pefforza/scorecard/ground-truth/uci-connect-4/`
  with its license notice, citation and SHA-256. The scorecard checks that
  Pefforza's rules generate exactly its positions, that the opening book
  agrees with every label it covers, and how many labels the exact solver
  proves within the `impossible` move budget (unfinished proofs are
  counted). The README shows these checks in a generated table.
- **Pascal Pons' six solver benchmark sets** (6 x 1,000 positions with
  exact scores) in the scorecard: the exact solver's exact-score match,
  wrong and unfinished proofs and time per set, and the book's score on the
  benchmark positions it holds. The files carry no license, so they are
  not shipped: `pefforza/scorecard/ground-truth/pons-benchmark/` pins their
  SHA-256s and the scorecard downloads them into a local cache
  (`PEFFORZA_CACHE_DIR` overrides its location), refusing any other bytes.
- **Held-out set** (`pefforza/agent/data/heldout_positions.json`): 3,000
  off-book mid-game positions with exact scores, none of which - up to
  mirroring - is on the opening book's lines, in the neural network's
  training set or in the oracle. The scorecard grades every tier on it and
  proves the disjointness on every run (`heldout.disjoint`), and
  `tests/test_heldout.py` fails when the book, the oracle, the network or
  its training set changes without the set being rebuilt. Built by
  `scripts/build_heldout_set.py`; the training set's canonical keys are
  kept in `pefforza/agent/data/neural_training_keys.xz`
  (`scripts/build_training_keys.py`).
- `python -m pefforza.agent.evaluate --oracle --oracle-set heldout` grades a
  tier on the held-out set; `--oracle-stride N` grades every N-th position,
  as the scorecard's samples do.
- A rate with no failure records `failure_upper95`, the exact one-sided 95%
  bound on the failure rate (about 3/n).
- `impossible` logs every move whose proof did not finish within the
  budget (INFO: `impossible: no proof within ... s at ply ...; playing the
  tactically-safe fallback, column ...`).
- **Compiled search core.** The exact solver's search runs in a C extension
  (`pefforza._csolver`), a port of the Python search that visits exactly
  the same nodes and returns the same values, much faster
  (`python scripts/check_csolver.py` prints both backends' times). Releases ship prebuilt
  wheels for CPython 3.10-3.13 on Linux (x86_64, aarch64), Windows (x64)
  and macOS (arm64, x86_64), each checked against the Python search before
  publishing. Building from source without a C compiler still works, on the
  pure-Python search, and an extension that is built but cannot be loaded
  is logged as a warning; `PEFFORZA_PURE_PYTHON=1` forces it. The search
  releases the GIL for other threads. The scorecard records the backend
  (`meta.solver_backend`) and does not compare timings across backends.

### Changed

- With the compiled core, `impossible` gives every off-book position its
  full move budget, so a shallow off-book position (a game joined in
  progress) can take up to 3 s instead of 50 ms; the 50 ms probe below
  ply 14 remains only on the pure-Python search.
- Wheels are now platform-specific (`pefforza-X.Y.Z-cp3XX-...whl`) instead
  of `py3-none-any`; the sdist builds the extension when it can.
- `neural` is no longer graded on the oracle, because its network was
  trained on part of it; the README's strength table drops its row and the
  held-out table reports it instead. The scorecard declares the
  `oracle.*.neural.*` metrics retired (`meta.retired`), and `compare` lists
  a declared retirement with its reason instead of failing on it.
- The package license expression is now `AGPL-3.0-or-later AND CC-BY-4.0`,
  because the wheel includes Tromp's CC BY 4.0 database; its notice is
  installed with the package's license files.

### Fixed

- The wheel smoke test imported the source checkout instead of the
  installed wheel for its `python -c` / `python -m` checks; it now runs
  them outside the checkout, and also loads the bundled dataset and runs
  the smoke scorecard from the wheel.

## [0.6.0] - 2026-12-11

First published release (PyPI and GitHub). Versions 0.2.0-0.5.0 below were
development milestones on `main`: they were never tagged or published.

Measured strength of this release, value-preserving moves against the exact
oracle (`python -m pefforza.agent.evaluate --oracle --difficulty <tier>
--oracle-source line|random`, Ryzen 5 5600X, 95% Wilson intervals):
`impossible` 545/546 game-line positions (99.0-100%) and 166 to 170 of 183
random positions in five runs (the count depends on how many proofs
finish within the budget); `neural` 526/546 and 170/183, not held out (395 of
the 729 oracle positions are in its training set). Vision is tested on
rendered scenes only.

### Added

- **Opening book for the `impossible` tier.** An exact opening book
  (`pefforza/agent/data/opening_book.xz`, 533k positions, 950 KiB) gives a
  strongly optimal move for every position the AI can reach up to ply 17,
  for both colors; past the book the exact solver proves a move whenever
  the proof fits the 3 s budget. On the oracle set's game lines the tier is
  value-preserving on 545 of 546 positions on a Ryzen 5 5600X.
- **Exact oracle evaluation** (`pefforza.agent.oracle`,
  `python -m pefforza.agent.evaluate --oracle --difficulty <tier>`): grades
  every move of any tier or checkpoint against native-solver scores for all
  columns of 729 bundled positions.
- `--difficulty` for `pefforza.agent.evaluate`, so tiers can be compared
  head to head as well as checkpoints.
- **`pefforza-physical` console script** with a `--watch` mode (continuous,
  debounced analysis through the same validator and difficulty tiers) and
  `--voice`.
- **Automatic board localization**: calibration finds the 6x7 hole lattice
  of the blue frame; ENTER accepts the outline (clicking corners still works).
- **Lighting adaptation**: every validated reading re-fits the HSV
  thresholds (`BoardDetector.adapt_colors`, `ColorProfile`), committed only
  when the new profile reproduces the reading exactly.
- Solver-distillation training (`python -m pefforza.agent.train --teacher`)
  with a convolutional policy (`pefforza.agent.networks.Connect4CNN`); PPO
  training now plays both colors, takes `--opponent` and `--init`.
- Offline data tooling in `scripts/`: `build_opening_book.py`,
  `build_oracle_set.py`, `build_teacher_set.py` (Pascal Pons' solver).
- Windows and macOS CI legs, a coverage ratchet (`fail_under`), headless
  end-to-end tests of the CLI, GUI and physical game loops, and a PyPI
  release workflow; every pull request runs the release's metadata checks.
- Package metadata: SPDX license expression (`AGPL-3.0-or-later`), the
  license file in the wheel, and project URLs (website, source, changelog,
  issues).

### Changed

- The bundled `neural` checkpoint is a CNN distilled from exact solver labels
  instead of an MLP trained with PPO against a random opponent: 96.3% (was
  59.7%) value-preserving moves on the oracle's game lines (not held out:
  340 of those 546 positions are in its training set); it beats the old
  checkpoint and draws `hard` with either color (deterministic agents, so
  one game per color).
- The `neural` tier masks full columns out of the policy distribution
  instead of falling back to the first legal column.
- `PerfectSolver.solve_root` proves root moves in interleaved rounds, so a
  cheap winning proof is no longer starved by expensive refutations.
- `main.py` is now a shim for `pefforza-physical --watch --voice --ai-color
  yellow`; it previously ran its own PPO-only loop.
- `SinglePlayerWrapper` observations are always from the agent's perspective
  and the agent plays second half of the time (was: always first).

## 0.5.0 - 2026-09-02 (untagged)

### Added

- Exact bitboard `impossible` tier with the anytime `solve_root` strategy;
  hardened to never return a refuted root move.

## 0.4.0 - 2026-09-02 (untagged)

### Added

- `PerfectSolver` phase 2: threat pruning, symmetry-canonical fixed-size
  transposition table, winning-spot move ordering.

## 0.3.0 - 2026-09-01 (untagged)

### Added

- Board-state validation for webcam readings (`BoardStateValidator`) and
  physical turn detection.
- Bitboard alpha-beta backend for the `hard` tier.

## 0.2.0 - 2026-09-01 (untagged)

### Added

- Installable package, console entrypoints, CI, and the bundled PPO
  checkpoint.

[Unreleased]: https://github.com/tzii/Pefforza_4/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/tzii/Pefforza_4/releases/tag/v0.6.0
