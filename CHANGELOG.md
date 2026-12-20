# Changelog

All notable changes to Pefforza are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/). Releases are tagged `vX.Y.Z`;
pushing a tag publishes a GitHub release with the sdist and prebuilt wheels
(see [Releasing](CONTRIBUTING.md#releasing)).

## [Unreleased]

### Added

- Anytime strong solving past the opening book: passing `strong=True` to
  `PerfectSolver.solve_root()`, `ExactAgent`, or `exact_agent()` refines
  proven wins and losses within the remaining move budget to pick the
  fastest win or slowest loss, keeping the proven move on timeout.
- Continuous board re-localization: `BoardDetector.relocalize()` detects
  camera or board movement beyond static jitter and updates the warp
  automatically while ignoring occluded frames; enabled by default in
  `pefforza-physical` (`--auto-relocalize` / `--no-auto-relocalize`).

## [0.6.1] - 2026-12-20

### Added

- `scripts/build_heldout_set.py --extra-training-keys` builds a comparison
  set that is also disjoint from a candidate network's training set, and
  `pefforza.agent.evaluate --oracle-file` grades on it, so a candidate and
  the bundled network are compared on positions neither learned from. The
  documented candidate workflow used to fail: the builder refused keys
  that did not describe the bundled model.
- `pefforza.agent.evaluate --opponent` takes the `hard`, `impossible` and
  `neural` tiers, so any two tiers can play head to head (for example
  `--difficulty neural --opponent hard --games 2`, two draws).

### Fixed

- `pefforza.agent.train.train()` now includes the `.zip` suffix on the
  checkpoint paths it logs and returns, matching the files written by
  Stable-Baselines3.
- `docs/search_engine.md` no longer describes `impossible`'s held-out proofs
  as often running into the budget: that was the pure-Python search; the
  README's held-out section gives the compiled core's figures.
- Distillation feeds its batches to the model's device: on a machine with
  CUDA, SB3 puts the policy on the GPU and training failed on CPU tensors.
- `python -m pefforza.agent.train --teacher ...` without `--seed` seeds the
  initial weights too (seed 0); the seed used to be applied after the model
  was built, so the documented command did not reproduce the network.
- The CI and release checks for the version's CHANGELOG section match the
  heading exactly (`scripts/changelog_section.py`): the version is no longer
  a regular expression (`## [0x6x0] - 2` passed for 0.6.0), the date must be
  a real `YYYY-MM-DD` date, and an empty section fails instead of
  publishing empty release notes.
- The compiled search core refuses a transposition table too large for the
  platform's address space with `OverflowError`; on a 32-bit build,
  `table_size_bits` 29 or 30 used to wrap the allocation size around to a
  tiny buffer. The published wheels are all 64-bit and were not affected.
- A truncated opening-book header (a file holding only the magic) is
  reported as a corrupt book, so `impossible` falls back to search instead
  of crashing on `struct.error`.
- Physical play, `--watch`: after a finished game was cleared, an AI playing
  red never recommended its opening move (the empty board was only
  "resynced", and the debouncer never analyzes the same reading twice). The
  reading that starts a new game is now analyzed like any other.
- Physical play: a full board is a draw. Before, a drawn board told a
  yellow AI to wait, and clearing it was rejected as a vanished token, so
  no new game could start.
- GUI watchdog: an AI move that wins, or that blocks either half of a
  double threat, is no longer logged as an ignored threat; only the first
  winning column found used to count.
- Evaluation and the scorecard no longer grade the heuristic under the name
  `neural` when its checkpoint is missing or broken: `build_opponent(...,
  strict=True)` raises `ModelUnavailableError`, `evaluate` exits with 2 and
  the scorecard run fails. Gameplay still falls back to the heuristic.
- Oracle grading treats an out-of-range column as an illegal move; before,
  an agent answering `-1` was graded on column 7.
- The held-out leakage check (`heldout.disjoint`) and the held-out builder
  now see the mirror image of a book child: a symmetric book entry stores
  one off-center move, so the mirrored child (for example `544434433555`)
  was not counted as on the book's line. The bundled 3,000 positions were
  already clean under the corrected check.
- The scorecard compare fails on a failing check even when the baseline
  lacks it or used another profile, and `compare` without a baseline fails
  on failing checks too. Before, a check added together with a bug was only
  reported as "new" and the pull request stayed green.
- A single lost value on the oracle's game lines now fails CI on any
  machine: the new check `oracle.line.impossible.every_move_preserving`
  enforces the 100% rule. The rate alone was not judged across machines,
  or within its 95% interval, once any move depended on the clock, so a
  545/546 run could pass.
- `impossible` no longer reports a timed-out move as proven. When the
  budget ran out after one root move was proven a draw but before the
  others were solved, the solver returned that draw as `proven_draw`, so
  the scorecard counted it as a proof even where another move won (for
  example the held-out position `1444463654455355512` under a 1 ms
  budget). It still plays the draw, now as `timeout_draw`; it is logged
  and counted as an unfinished proof.

### Changed

- `impossible` keeps every move within its time budget: the proof search
  stops 50 ms before the budget ends (`DEADLINE_MARGIN`, at most a quarter
  of the budget), so the board conversion, the book lookup and the fallback
  choice fit inside it too. Before, the search alone had the full 3 s, and
  the slowest of the 183 random oracle moves took 3.0009 s on the CI runner
  (`oracle.random.impossible.latency_max` in `benchmarks/scorecard.json`).
  The scorecard compare now fails any move over the budget; it used to
  allow 10% more.
- Releases are published as GitHub releases only, with the sdist and the
  prebuilt wheels attached; publishing to PyPI is off (the release
  workflow's `publish` job runs only when the repository variable
  `PYPI_PUBLISH` is `true`).

## [0.6.0] - 2026-12-12

First published release, on GitHub (not on PyPI). Versions 0.2.0-0.5.0
below were development milestones on `main`: they were never tagged or
published.

Measured strength of this release, from `benchmarks/scorecard.json`
(`python -m pefforza.scorecard --profile full` on the CI runner, an Intel
Xeon 6975P-C, with the compiled search core and 3 s per move; 95% Wilson
intervals): `impossible` plays a value-preserving move on 1000/1000
held-out positions (99.6-100%), 546/546 oracle game-line positions
(99.3-100%) and 175/183 random oracle positions (91.6-97.8%; 33 proofs
did not finish within the budget); `neural` on 2899/3000 held-out
positions (95.9-97.2%). The exact solver proves the label of 73 of the
101 sampled positions of Tromp's database within the budget (62.9-80.1%)
and gets none wrong. Vision is tested on rendered scenes only.

### Added

- **Opening book for the `impossible` tier.** An exact opening book
  (`pefforza/agent/data/opening_book.xz`, 533k positions, 950 KiB) gives a
  strongly optimal move for every position the AI can reach up to ply 17,
  for both colors; past the book the exact solver proves a move whenever
  the proof fits the 3 s budget.
- **Compiled search core.** The exact solver's search runs in a C extension
  (`pefforza._csolver`), a port of the Python search that visits exactly
  the same nodes and returns the same values, much faster
  (`python scripts/check_csolver.py` prints both backends' times). Releases
  ship prebuilt wheels for CPython 3.10-3.13 on Linux (x86_64, aarch64),
  Windows (x64) and macOS (arm64, x86_64), each checked against the Python
  search before publishing. Building from source without a C compiler
  still works, on the pure-Python search, and an extension that is built
  but cannot be loaded is logged as a warning; `PEFFORZA_PURE_PYTHON=1`
  forces it. The search releases the GIL for other threads.
- **Exact oracle evaluation** (`pefforza.agent.oracle`,
  `python -m pefforza.agent.evaluate --oracle --difficulty <tier>`): grades
  every move of any tier or checkpoint against native-solver scores for all
  columns of 729 bundled positions. `--oracle-set heldout` grades on the
  held-out set; `--oracle-stride N` grades every N-th position, as the
  scorecard's samples do.
- `--difficulty` for `pefforza.agent.evaluate`, so tiers can be compared
  head to head as well as checkpoints.
- **Scorecard** (`python -m pefforza.scorecard`): writes `scorecard.json`
  with every measured claim - perft against OEIS A212693, every tier on the
  oracle and the held-out set with sample sizes and 95% Wilson intervals,
  the positions each tier gets wrong, and for `impossible` the source of
  every move (book, proof, budget fallback, safety net) and latency
  percentiles - plus the command, git commit, machine, search backend
  (`meta.solver_backend`) and data checksums. `compare` fails on any
  regression and does not compare timings across machines or backends;
  `render` generates the README tables. CI runs it on every pull request
  against the committed `benchmarks/scorecard.json`. A rate with no
  failure records `failure_upper95`, the exact one-sided 95% bound on the
  failure rate (about 3/n). `neural` is graded on the held-out set only,
  because its network was trained on part of the oracle: the scorecard
  declares its oracle metrics retired (`meta.retired`), and `compare`
  lists a declared retirement with its reason instead of failing on it.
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
- `ExactAgent` (behind the `impossible` tier) records how it chose its last
  move (`last_decision`), and `impossible` logs every move whose proof did
  not finish within the budget (INFO: `impossible: no proof within ... s
  at ply ...; playing the tactically-safe fallback, column ...`).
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
  end-to-end tests of the CLI, GUI and physical game loops, and a release
  workflow that builds and checks the sdist and wheels for every version
  tag; every pull request runs the release's metadata checks and builds its
  wheels.
- Package metadata: SPDX license expression
  (`AGPL-3.0-or-later AND CC-BY-4.0`, because the wheel includes Tromp's
  CC BY 4.0 database), the license files in the wheel, and project URLs
  (website, source, changelog, issues).

### Changed

- The bundled `neural` checkpoint is a CNN distilled from exact solver labels
  instead of an MLP trained with PPO against a random opponent; it beats
  the old checkpoint and draws `hard` with either color (deterministic
  agents, so one game per color).
- The `neural` tier masks full columns out of the policy distribution
  instead of falling back to the first legal column.
- `PerfectSolver.solve_root` proves root moves in interleaved rounds, so a
  cheap winning proof is no longer starved by expensive refutations.
- With the compiled core, `impossible` gives every off-book position its
  full move budget, so a shallow off-book position (a game joined in
  progress) can take up to 3 s instead of 50 ms; the 50 ms probe below
  ply 14 remains only on the pure-Python search.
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

[Unreleased]: https://github.com/tzii/Pefforza_4/compare/v0.6.1...HEAD
[0.6.1]: https://github.com/tzii/Pefforza_4/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/tzii/Pefforza_4/releases/tag/v0.6.0
