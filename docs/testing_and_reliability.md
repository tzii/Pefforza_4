# Testing Strategy, Error Handling and Reliability

> 🇮🇹 [Versione italiana](it/testing_and_reliability.md)

How Pefforza is tested, how runtime errors are contained, and the
reliability and safety considerations behind the design.

---

## 1. Testing strategy

The suite uses `pytest` with coverage (`pytest-cov`). Every test is
**headless**: no webcam, audio device, display or trained model is needed.
Pygame runs on SDL's dummy driver, human input is scripted, and the camera
is replaced by fakes or by boards rendered in code.

```bash
python -m pytest --cov=pefforza
```

CI runs the suite on Python 3.10-3.13 (Ubuntu) plus Windows and macOS; one
job runs ruff, and mypy for Python 3.12+ and each of those systems; the
3.10 and 3.11 legs run their own mypy, with the older NumPy they install. CI
enforces a coverage floor (`fail_under` in `pyproject.toml`, a ratchet that
only goes up). Every leg must build the
compiled search core; one leg (Ubuntu, Python 3.10) runs the whole suite on
the pure-Python search instead (`PEFFORZA_PURE_PYTHON=1`). A separate job
builds the wheel, installs it in a clean venv and checks the console
scripts, the bundled checkpoint, the opening book and the compiled core
against the Python search (`scripts/check_csolver.py`), and also installs
the sdist with no working C compiler to check that the pure-Python
fallback installs and plays. The `wheels` job builds the release wheels
with cibuildwheel on Linux (x86_64, aarch64), Windows and macOS (arm64,
x86_64) and runs the same check on each.

### Test files

| Test file | Area | What it checks |
|:---|:---|:---|
| [test_rules.py](../tests/test_rules.py) | Pure game logic | Wins in all directions, full columns, perspective swap. |
| [test_connect4_env.py](../tests/test_connect4_env.py) | Gymnasium env | `step()`, illegal-move penalty, wins and draws. |
| [test_minimax.py](../tests/test_minimax.py) | Matrix baseline | Fixed-depth search, time budget, iterative deepening. |
| [test_bitboard_search.py](../tests/test_bitboard_search.py) | `hard` engine | Differential tests against the matrix baseline (same score and move), with/without TT, under mirroring. |
| [test_perfect_solver.py](../tests/test_perfect_solver.py), [test_exact_agent.py](../tests/test_exact_agent.py) | Exact solver | Exact scores, threat pruning, symmetry, anytime `solve_root` guarantees. |
| [test_csolver.py](../tests/test_csolver.py) | Compiled search core | Same scores **and node counts** as the Python search on oracle and held-out positions (with a colliding 2^10 table and a 2^16 one), same `analyze` and `solve_root` decisions, node limits, deadlines, GIL release and refusal of concurrent calls, argument validation, backend selection, a broken extension logged. Skips without the extension unless `PEFFORZA_REQUIRE_CSOLVER=1` (set in CI). |
| [test_opening_book.py](../tests/test_opening_book.py) | Opening book | Format round trip, mirrored lookups, corruption handling, **closure** (following its own book the AI never leaves it before ply 17, whatever the opponent plays), tier wiring. |
| [test_oracle.py](../tests/test_oracle.py) | Exact oracle | Well-formed set, **every book move exactly optimal** against independent scores, `impossible` perfect on the endgame slice, CLI. |
| [test_tromp.py](../tests/test_tromp.py) | External ground truth | Dataset checksums are enforced (a changed file is refused), the `.Z` decoder round-trips and rejects corrupt streams, row parsing rejects floating stones and won positions, Tromp's 67,557 positions are exactly the set Pefforza's rules generate, the book agrees with every label it covers, and a wrong book value or a wrong proof is counted. The move labels walked back from the database agree with a plain search and with the book. |
| [test_pons.py](../tests/test_pons.py) | External ground truth | Pons' sets are pinned by checksum and not shipped; move-sequence parsing rejects illegal and finished games; the download is verified, cached, re-fetched when the cache is corrupt and refused when the bytes differ (against a local HTTP server, no internet); the per-set metrics count exact, wrong and unfinished proofs (on synthetic sets, since the real files may not be redistributed). |
| [test_scorecard.py](../tests/test_scorecard.py) | Scorecard | Wilson intervals, perft against OEIS A212693, move provenance of `impossible`, every compare rule (deterministic, clock-dependent, removed and retired metrics), README rendering and `--check`, the CLI end to end. |
| [test_heldout.py](../tests/test_heldout.py) | Leakage check | No held-out position, up to mirroring, is on the book's lines, in the network's training set or in the oracle, and the set records the bundled book, oracle, training set and model; every kind of overlap, a stale record and a retrained model are each caught; the training-key file format; `evaluate --oracle-set heldout`. |
| [test_blocks_threats.py](../tests/test_blocks_threats.py) | Tactical safety | `medium`, `hard` and `impossible` always block a three or take an immediate win. |
| [test_difficulty.py](../tests/test_difficulty.py), [test_evaluate.py](../tests/test_evaluate.py), [test_full_game_sim.py](../tests/test_full_game_sim.py) | Tiers and harness | Registry, fallbacks, full simulated games. |
| [test_train.py](../tests/test_train.py) | Neural pipeline | CNN shapes, teacher targets, distillation learns, save/load round trip, both-color wrapper, PPO smoke run. |
| [test_board_detector.py](../tests/test_board_detector.py) | Classification | Synthetic boards at several resolutions, confidences. |
| [test_vision_auto.py](../tests/test_vision_auto.py) | Localization and lighting | Boards rendered into cluttered scenes under perspective: corners found within 15% of a cell, grid read exactly; partial boards rejected; dim light breaks the default thresholds and adaptation recovers; labelled real photos in `tests/fixtures/vision/` are picked up automatically. |
| [test_board_validation.py](../tests/test_board_validation.py) | Reading validation | Gravity, counts, outcomes, transitions, new-game detection. |
| [test_play_physical.py](../tests/test_play_physical.py) | AR assistant | Decision path, debouncing, main loop with a fake camera. |
| [test_game_loops.py](../tests/test_game_loops.py) | CLI and GUI | Full games end to end, watchdog diagnostics. |
| [test_gui.py](../tests/test_gui.py), [test_gui_game.py](../tests/test_gui_game.py) | Desktop playground | Every control during search, animation and after the game; undo, hints, winning cells; the real worker process: cancellation, crash, illegal or late answers, start-up allowance. |
| [test_lessons.py](../tests/test_lessons.py) | Tactical lessons | Each position is reachable and its answer set is complete, by trying every move and reply. |
| [test_camera_reliability.py](../tests/test_camera_reliability.py), [test_terminal_game.py](../tests/test_terminal_game.py), [test_search_inputs.py](../tests/test_search_inputs.py) | Failure paths | Stale results never drawn over a newer board, devices released, agents isolated from the real board, malformed boards refused. |
| [test_cli.py](../tests/test_cli.py), [test_diagnose.py](../tests/test_diagnose.py), [test_voice.py](../tests/test_voice.py) | Entrypoints, diagnostics, speech | `--help` smoke tests, diagnostic loop, voice queue lifecycle. |

### Measuring perfect play

Beating weaker opponents says little about a near-perfect player, so the
`impossible` tier is graded against an **exact oracle**: 686 distinct positions with
the native solver's score for every column (`pefforza/agent/data/
oracle_positions.json`). For each position the evaluated agent's move is
*value-preserving* if it keeps the game-theoretic outcome and *exactly
optimal* if it also has the best score (fastest win / slowest loss):

```bash
python -m pefforza.agent.evaluate --oracle --difficulty impossible
```

### The scorecard

`python -m pefforza.scorecard` measures every claim at once and writes
`scorecard.json`: perft against [OEIS A212693](https://oeis.org/A212693),
the rules, opening book, exact solver and opening moves against John Tromp's 8-ply
database (UCI #26, shipped unmodified in
`pefforza/scorecard/ground-truth/uci-connect-4/` with its CC BY 4.0
notice and checksum), the exact solver and the book against Pascal Pons'
six benchmark sets (downloaded on first use and verified against pinned
checksums, since they may not be redistributed), every tier but `neural`
on the oracle and every tier on the held-out set (with sample sizes, 95%
Wilson intervals, the positions each tier gets wrong, and for `impossible`
how many moves came from the book, a finished proof, the budget fallback or
the safety net, plus latency percentiles), together with the command, git
commit, machine and data checksums. The held-out set
(`pefforza/agent/data/heldout_positions.json`, 3,000 off-book mid-game
positions) is proven on every run to share no position, up to mirroring,
with the book's lines, the network's training set or the oracle; `neural`
is graded only there, because its network was trained on part of the
oracle. CI runs the scorecard on every pull request, shows it next to the
committed baseline `benchmarks/scorecard.json` and fails on any regression,
including any failing check, new or not, and a single lost value on the
oracle's game lines (`oracle.line.impossible.every_move_preserving`);
the README's strength, held-out and ground-truth tables are generated from that file
(`python -m pefforza.scorecard render README.md`). Rules and the update
procedure: [benchmarks/README.md](../benchmarks/README.md).

---

## 2. Error handling and edge cases

1. **Fail-soft audio**: `pyttsx3` initialization is wrapped; without an
   audio driver (common on headless Linux or Docker) a warning is logged and
   speech is disabled. A playback error in the worker disables further
   attempts without reaching the game thread.
2. **User input validation**: the CLI and GUI check every human move
   before it reaches `Connect4Env` (which would end the episode with a
   penalty) and ask again.
3. **Untrusted camera readings**: `BoardStateValidator` rejects readings
   that violate gravity, turn order, outcome consistency or the history, so
   a hand over the board never becomes a position; `--watch` additionally
   requires a reading to be stable for several frames. If the same position
   returns after an occlusion, the camera can readjust its color thresholds
   without starting another search or repeating the voice announcement.
4. **Self-checking adaptation**: new color thresholds are committed only if
   they reproduce the validated reading exactly.
5. **AI move sanitization**: an agent returning an illegal column is
   replaced by a legal one; the neural tier masks full columns out of its
   policy in the first place. ONNX evaluation requires one batch of seven
   finite floating-point scores. A malformed result stops grading. During
   casual play the interface reports a switch to the medium heuristic.
6. **Fallbacks**: a missing or unreadable `neural` checkpoint (or missing
   `stable-baselines3`) falls back to the heuristic; a missing or corrupt
   opening book logs a warning and the exact solver plays the opening with
   its tactically-safe fallback; board localization that is not confident
   returns `None` and the user clicks the corners.

---

## 3. Security, privacy and reliability

* **Privacy**: video is processed in memory, locally. No frame is uploaded
  or written to disk, except the `vision_debug.png` snapshot the user saves
  explicitly with `s` in the diagnostic tool.
* **Model loading**: Stable-Baselines3 checkpoints are zip files that can
  contain pickled objects; load only checkpoints you trust (the bundled one
  is produced by `scripts/` + `pefforza.agent.train` from this repository).
  The opening book is a plain compressed array file validated on load.
* **Crash prevention**: speech and rendering run in isolated contexts;
  `finally` blocks release the camera, windows and Pygame on every exit
  path.
* **Supply chain**: CI pins third-party actions by commit SHA and runs with
  read-only permissions; releases are built and checked by CI and
  published as GitHub releases. Publishing to PyPI is off; when switched
  on it uses Trusted Publishing, without stored tokens, and waits for the
  maintainer's approval.
