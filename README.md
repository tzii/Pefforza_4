<p align="center">
  <img src="https://raw.githubusercontent.com/tzii/Pefforza_4/main/assets/pefforza4-banner.png" alt="Pefforza 4 - Connect 4, AI, vision, and voice" width="100%">
</p>

<h1 align="center">Pefforza 4</h1>

<p align="center">
  <strong>Connect Four with an exact opening book and solver, computer vision, and voice interaction.</strong>
</p>

<p align="center">
  <a href="https://github.com/tzii/Pefforza_4/actions/workflows/ci.yml">
    <img src="https://github.com/tzii/Pefforza_4/actions/workflows/ci.yml/badge.svg" alt="CI status">
  </a>
  <img src="https://img.shields.io/badge/Python-3.10--3.13-3776AB?logo=python&logoColor=white" alt="Python 3.10 to 3.13">
  <img src="https://img.shields.io/badge/license-AGPL--3.0-blue" alt="AGPL-3.0 license">
</p>

<p align="center">
  <a href="https://tzii.github.io/Pefforza_4/">Project website &amp; demo</a> &bull;
  <a href="#quick-start">Quick start</a> &bull;
  <a href="#play">Play</a> &bull;
  <a href="#how-strong-is-each-tier">Strength</a> &bull;
  <a href="https://github.com/tzii/Pefforza_4/blob/main/docs/PROJECT_DEEP_DIVE.md">Technical docs</a>
  (<a href="https://github.com/tzii/Pefforza_4/blob/main/docs/it/PROJECT_DEEP_DIVE.md">italiano</a>)
</p>

Pefforza 4 turns Connect Four into a complete AI project. A webcam finds a
real 6x7 board on its own and reads it, the agent chooses a move, and an
augmented-reality overlay shows the recommendation while optional
text-to-speech comments on the game. The same engine also runs without
hardware in a terminal or Pygame GUI.

## Features

- **Near-perfect play** - the `impossible` tier combines an exact opening
  book (every position it can reach up to ply 17, generated offline by a
  native solver) with an exact solver, compiled to C, under a 3 s budget,
  and is graded move by move against an exact oracle
  ([measured results](#how-strong-is-each-tier)).
- **Five AI levels** - random, a 1-ply heuristic, bitboard alpha-beta, the
  book + solver tier, and a convolutional network distilled from exact
  solver labels.
- **Computer vision** - automatic board localization from the lattice of
  holes, HSV classification that adapts to the room's lighting, and a
  validator that rejects readings breaking gravity, turn order or the game
  history (a hand, a falling token). So far vision is tested on rendered
  scenes only: the repository holds no real camera footage yet.
- **Voice interaction** - non-blocking, fail-soft commentary via `pyttsx3`
  automatically disables itself if audio is unavailable.
- **Three play modes** - terminal CLI, a desktop playground with undo, hints
  and six tactical lessons, or an AR assistant for a real board (on demand
  or continuously watching).

## Quick start

```bash
git clone https://github.com/tzii/Pefforza_4.git
cd Pefforza_4
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install -e ".[dev]"
pefforza-gui --difficulty impossible
```

Plain requirements files work too: `pip install -r requirements-dev.txt`
(runtime + dev) or `pip install -r requirements.txt` (runtime only).

## Architecture

![Pefforza project structure](https://raw.githubusercontent.com/tzii/Pefforza_4/main/assets/structure.png)

### Project layout

- `pefforza/` — installable package
  - `constants.py`, `rules.py` — board geometry and pure game logic (no heavy deps).
  - `cli/` — entrypoints (`play_cli`, `play_gui`, `play_physical`).
  - `agent/difficulty.py` — the difficulty tier registry.
  - `agent/search/` — bitboards, the `hard` alpha-beta engine, the exact solver and the opening book; `_csolver.c` — the exact solver's search compiled to C (optional extension, same nodes and values as the Python search).
  - `agent/oracle.py` — exact-oracle grading of any agent.
  - `agent/data/` — the opening book, the oracle set, the held-out set and the neural training set's canonical keys; `agent/models/` — the neural checkpoint.
  - `scorecard/` — `python -m pefforza.scorecard`: every measured claim, compared and rendered into this README; `scorecard/ground-truth/` — datasets from outside the project, each with its license and checksum.
  - `agent/networks.py`, `agent/train.py` — CNN policy, solver distillation and PPO.
  - `envs/connect4_env.py` — Gymnasium environment.
  - `vision/` — board localization, adaptive classification, reading validation, diagnostics.
  - `interaction/voice.py` — thread-safe TTS wrapper.
- `play_cli.py`, `play_gui.py`, `play_physical.py`, `main.py` — thin shims so `python play_cli.py` keeps working; `main.py` runs the physical assistant in watch mode with voice.
- `scripts/` — offline tooling: native-solver wrapper, book / oracle / teacher-data builders, benchmarks.
- `notebooks/` — exploratory work (training demo, vision debugging, etc.).
- `tests/` — headless pytest suite (no camera, audio, or trained model needed).

## Requirements

- Python 3.10 – 3.13
- No C/C++ toolchain needed to install a release: each
  [GitHub release](https://github.com/tzii/Pefforza_4/releases) carries
  wheels with the compiled solver (`pip install` the file for your Python
  and OS; releases are not on PyPI). A source checkout builds it when a C
  compiler is present and otherwise falls back to the slower pure-Python
  search
  ([details](https://github.com/tzii/Pefforza_4/blob/main/docs/development_and_ops.md#prerequisites)).
  Stable-Baselines3 pulls in PyTorch; CPU is enough for inference and
  small-scale training.

## Play

The opponent is selectable via `--difficulty`:

| Tier | Engine | Notes |
|---|---|---|
| `easy` | random | Picks any legal column |
| `medium` | 1-ply heuristic | Win-if-you-can, block-if-you-must, prefer center |
| `hard` (default) | opening book up to ply 8, then bitboard alpha-beta depth 8 | Perfect opening, then its own judgment: it knows which threats will count, but it can be beaten |
| `impossible` | opening book + exact solver (~3s) | Exact book moves up to ply 17; past the book, a proven move when the proof fits the 3 s budget, otherwise a tactically-safe fallback (one-ply safety only) |
| `neural` | CNN distilled from exact solver labels | The network's own judgment, no search |

### How strong is each tier?

Every tier is graded move by move against an exact oracle: 686 distinct positions
(`pefforza/agent/data/oracle_positions.json`) with the native solver's score
for every column. A move is *value-preserving* if it keeps the
game-theoretic outcome (won stays won, drawn stays drawn) and *exactly
optimal* if it also wins fastest or loses slowest. *Game lines* (n = 507)
come from games in which the graded side plays perfectly; *random*
positions (n = 179) come from two noisy players and are mostly off-book.

<!-- scorecard:strength:begin -->
| Tier | Value-preserving, game lines | Value-preserving, random | Exactly optimal, game lines |
|---|---:|---:|---:|
| `impossible` | 507/507 = 100% (99.2-100%) | 179/179 = 100% (97.9-100%) | 507/507 = 100% (99.2-100%) |
| `hard` | 483/507 = 95.3% (93.1-96.8%) | 173/179 = 96.6% (92.9-98.5%) | 439/507 = 86.6% (83.3-89.3%) |
| `medium` | 402/507 = 79.3% (75.5-82.6%) | 150/179 = 83.8% (77.7-88.5%) | 287/507 = 56.6% (52.3-60.9%) |
| `easy` | 344/507 = 67.9% (63.7-71.8%) | 118/179 = 65.9% (58.7-72.5%) | 168/507 = 33.1% (29.2-37.3%) |

Brackets are 95% Wilson confidence intervals. Generated from [`benchmarks/scorecard.json`](https://github.com/tzii/Pefforza_4/blob/main/benchmarks/scorecard.json) by `python -m pefforza.scorecard --profile full` at commit `d84333fad4` on AMD EPYC 7763 64-Core Processor (Linux, Python 3.12.16, GitHub Actions, compiled search core), 2026-12-25.

On that machine, with a 3 s budget per move, 0 of its 507 game-line moves came from the budget fallback and 1 of its 179 random moves came from the budget fallback (no proof finished in time). Game-line positions where `impossible` lost the value: none.

`neural` is not in this table: 352 of the 686 oracle positions (301 game-line, 51 random) are, up to mirroring, in the set its network was trained on. It is graded on the held-out positions below.
<!-- scorecard:strength:end -->

`python -m pefforza.scorecard` re-measures every number here (and more:
decision sources, latency percentiles, positions where some move loses the
value) and writes `scorecard.json`; one cell alone is reproduced by
`python -m pefforza.agent.evaluate --oracle --difficulty <tier> --oracle-source line`
(or `random`; `easy` and `medium` use seed 0). CI re-runs the scorecard on
every pull request and fails on any regression
([how it works](https://github.com/tzii/Pefforza_4/blob/main/benchmarks/README.md)).

`impossible` is not perfect yet. Past its book it proves a move only when
the proof fits the 3 s budget, so how often it falls back to the
tactically-safe move - and whether that loses a won game - depends on the
CPU. The positions at risk are off-book ones, the kind it meets
when it joins a game in progress (for example on a physical board).

`neural` plays from the network alone, without search. Head-to-head
matches say little about it: every tier except `easy` and `medium` is
deterministic and openings are not randomized, so a "100-game" match is two
distinct games, one per color. Against `hard` it draws one and loses
the other (`python -m pefforza.agent.evaluate --difficulty neural --opponent hard
--games 2`).

#### Held-out positions

The oracle's game lines run through the opening book, and the network was
trained on part of the oracle, so neither measures play the engine has not
seen before. The held-out set
([`pefforza/agent/data/heldout_positions.json`](https://github.com/tzii/Pefforza_4/blob/main/pefforza/agent/data/heldout_positions.json),
built by [`scripts/build_heldout_set.py`](https://github.com/tzii/Pefforza_4/blob/main/scripts/build_heldout_set.py))
does: off-book mid-game positions scored by the same native solver, none of
which - up to mirroring - is a book position, one book move after a book
position, in the network's training set or in the oracle. The scorecard
proves that again on every run, and fails if the book, the oracle, the
network or its training set changes without the held-out set being rebuilt.

<!-- scorecard:heldout:begin -->
3,000 positions between plies 12 and 30, at most 2 per game from 2,200 seeded games in which each side plays the solver's best move with probability 0.6 and a random legal move otherwise; scored by Pons' solver (commit `d6ba50d`). Disjoint from the opening book's lines, the network's training set and the oracle: pass.

| Tier | Positions | Value-preserving | Value-preserving, critical | Exactly optimal |
|---|---|---:|---:|---:|
| `impossible` | every 3rd (n = 1,000) | 1000/1000 = 100% (99.6-100%) | 497/497 = 100% (99.2-100%) | 1000/1000 = 100% (99.6-100%) |
| `neural` | all 3,000 | 2899/3000 = 96.6% (95.9-97.2%) | 1366/1467 = 93.1% (91.7-94.3%) | 2672/3000 = 89.1% (87.9-90.1%) |
| `hard` | all 3,000 | 2912/3000 = 97.1% (96.4-97.6%) | 1379/1467 = 94.0% (92.7-95.1%) | 2695/3000 = 89.8% (88.7-90.9%) |
| `medium` | all 3,000 | 2596/3000 = 86.5% (85.3-87.7%) | 1063/1467 = 72.5% (70.1-74.7%) | 2007/3000 = 66.9% (65.2-68.6%) |
| `easy` | all 3,000 | 2120/3000 = 70.7% (69.0-72.3%) | 587/1467 = 40.0% (37.5-42.5%) | 1047/3000 = 34.9% (33.2-36.6%) |

*Critical* positions are those where at least one legal move loses the value.

With a 3 s budget per move, 0 of `impossible`'s 1000 moves came from the budget fallback; its slowest move took 0.244 s and its p99 was 0.129 s (0.104-0.207). It lost the value in no position.

`impossible` kept the value in all 1,000 positions, which bounds its error rate below 3.0 in 1,000 (one-sided 95%).

One row alone: `python -m pefforza.agent.evaluate --oracle --oracle-set heldout --difficulty <tier>` (`impossible`: add `--oracle-stride 3`).
<!-- scorecard:heldout:end -->

#### Checked against data from outside the project

The oracle is labelled by the same native solver that built the opening
book, so a mistake they share would go unnoticed. These checks compare
Pefforza with counts and labels computed by other people:

<!-- scorecard:ground-truth:begin -->
| Check | Against | Result |
|---|---|---:|
| Legal positions after each ply, 0 to 10 | [OEIS A212693](https://oeis.org/A212693) | pass |
| Every 8-ply position with no win and no forced move, up to mirroring | Tromp's database[^tromp], 67,557 positions | pass |
| Opening book: win/draw/loss of the database positions it holds | Tromp's database | 67557/67557 = 100% (100-100%) |
| Exact solver: win/draw/loss proven within 3 s | every 675th database position (n = 101) | 98/101 = 97.0% (91.6-99.0%) |
| `impossible`: moves that keep the win/draw/loss value | all 12,574 earlier positions Tromp's database can judge | 12574/12574 = 100% (100-100%) |
| `hard`: moves that keep the win/draw/loss value | every 40th of 12,574 earlier positions Tromp's database can judge | 315/315 = 100% (98.8-100%) |
| Opening book: exact score of the benchmark positions it holds | Pons' benchmark[^pons] | 1128/1128 = 100% (99.7-100%) |

Of the 101 database positions given to the solver, 3 did not finish within the budget and 0 were proven wrong.
The earlier positions are those before ply 8 where the database and the rules alone settle every move's value, at least one move loses value and neither side can win at once.

The exact solver on Pons' benchmark sets[^pons], exact score proven within 3 s:

| Set | Positions | Exact score | Unfinished | Wrong | Mean time |
|---|---|---:|---:|---:|---:|
| End-Easy | every position | 1000/1000 = 100% (99.6-100%) | 0 | 0 | 0.000 s |
| Middle-Easy | every position | 1000/1000 = 100% (99.6-100%) | 0 | 0 | 0.000 s |
| Middle-Medium | every 10th | 100/100 = 100% (96.3-100%) | 0 | 0 | 0.003 s |
| Begin-Easy | every position | 1000/1000 = 100% (99.6-100%) | 0 | 0 | 0.000 s |
| Begin-Medium | every 20th | 50/50 = 100% (92.9-100%) | 0 | 0 | 0.124 s |
| Begin-Hard | every 20th | 27/50 = 54.0% (40.4-67.0%) | 23 | 0 | 1.761 s |
<!-- scorecard:ground-truth:end -->

[^tromp]: John Tromp's Connect-4 database (1995), UCI Machine Learning
    Repository dataset 26, [doi:10.24432/C59P43](https://doi.org/10.24432/C59P43),
    licensed CC BY 4.0. It ships unmodified, with its checksum and license
    notice, in [`pefforza/scorecard/ground-truth/uci-connect-4/`](https://github.com/tzii/Pefforza_4/tree/main/pefforza/scorecard/ground-truth/uci-connect-4).

[^pons]: The six 1,000-position test sets of Pascal Pons'
    [solver tutorial](http://blog.gamesolver.org/solving-connect-four/02-test-protocol/),
    with exact scores. They carry no license, so they are not shipped: the
    scorecard downloads them and checks pinned SHA-256s
    ([details](https://github.com/tzii/Pefforza_4/tree/main/pefforza/scorecard/ground-truth/pons-benchmark)).
    Pefforza's book was generated with Pons' solver, so the book row checks
    against an independently published reference, not an independent author.

Details: [search engine notes](https://github.com/tzii/Pefforza_4/blob/main/docs/search_engine.md).

### Terminal

After any `pip install` (editable or from a wheel), the console command is
`pefforza-cli`; the repo-root script works too:

```bash
pefforza-cli                                        # default: hard
python play_cli.py --difficulty impossible          # opening book + exact solver, up to ~3 s per move
python play_cli.py --difficulty medium --voice      # easier opponent + TTS
python play_cli.py --difficulty neural --model my.zip
```

### Review a game

After a desktop round, the solver checks your moves in order. If it proves
you gave up a win or draw, choose **Try this turn again** or press `T`.
You play X from the position just before that move, against the same
difficulty. Hints and undo still work. Press `R` to start a fresh round.

Both games print a replay code. Each digit is a column from 1 to 7, starting
with X. Join the two lines if the desktop display wraps a long game.

```bash
pefforza-review 4433221        # review both players, even for a partial game
pefforza-gui --position 44     # retry move 3 on the desktop
pefforza-cli --position 44     # or play it in the terminal
```

In this game X won, but on move three, column 3 gave O a forced win.
Column 4 would have kept X's winning position. The review shows the board
before the mistake and gives both retry commands. You can also supply any
legal, unfinished sequence ending with O's move to `--position`.

The opening book and exact solver compare wins, draws and losses for the
player moving. A slower win still counts as a win. A search that runs out of
time leaves that move **unresolved**, so an earlier mistake may be unknown.
Use `pefforza-review 4433221 --seconds 1` to allow more time per move
(default 0.1 seconds, maximum 10). From a checkout, use
`python -m pefforza.cli.review` with the same arguments.

### Desktop playground

```bash
pefforza-gui --difficulty impossible
pefforza-gui --lessons                # six short tactical puzzles
python play_gui.py                    # the same, from a source checkout
```

![The desktop playground: the board, turn feedback, difficulty, hint, undo and lessons](https://raw.githubusercontent.com/tzii/Pefforza_4/main/assets/pefforza-playground.png)

You play X (coral), the AI plays O (gold). The AI searches in its own
process, so the window never freezes and every control works while it thinks.

| Control | Action |
|---|---|
| Click a column, or `1`-`7` | Drop a piece |
| Left / Right, then `Enter` or `Space` | Choose a column and drop |
| `H` | Hint: a win, a block, or a move that avoids an immediate loss, with the reason |
| `U` | Undo to your previous decision, even while the AI thinks or after the game |
| `T` | Retry a proven mistake after the game |
| `R` | New round |
| `D` | Next difficulty (starts a new round) |
| `L` / `N` | Lessons on or off / next lesson |
| `Esc` | Quit |

Hints look one reply ahead: they are a teaching aid, not a proof. The lessons
cover the three ways to win, a block, a double threat and a move that must
not be played; their answers are checked exhaustively in
[`tests/test_lessons.py`](https://github.com/tzii/Pefforza_4/blob/main/tests/test_lessons.py).
`--no-animate` turns off motion. If the chosen AI cannot be loaded or stops
answering, the panel names the opponent that actually plays.

### Physical board (AR assistant)

```bash
pefforza-physical                                    # default: hard, on demand
pefforza-physical --difficulty impossible --watch --voice
pefforza-physical --difficulty medium --ai-color yellow --camera 0
```

When the camera window opens, the board is located automatically and
outlined - press `ENTER` to accept it, or click its four corners (any order)
to set them by hand. Then press `SPACE` to analyse the current board (or use
`--watch` to analyse continuously: a reading is used once it has been
stable for a few frames, and each new recommendation is announced once).
The picture keeps moving while the AI thinks.
`r` resets board tracking, `q` quits. Every reading is validated (gravity,
turn order, game history) before the AI sees it, and validated readings
re-fit the color thresholds to the current lighting.

The camera feed is mirrored for a natural experience, so the arrow is drawn
in display space while the printed/spoken recommendation is translated to
the physical board's column numbering (what you count on the real board,
left to right).

`python main.py` is a shortcut for `pefforza-physical --watch --voice
--ai-color yellow` (extra arguments are forwarded, e.g. `--no-voice`).

### Verify the vision pipeline

If physical-board play feels off, check what the detector actually sees:

```bash
python -m pefforza.vision.diagnose             # default camera 0
python -m pefforza.vision.diagnose --camera 1
python -m pefforza.vision.diagnose --flip      # mirror feed first
```

After calibration the tool overlays each detected cell with `X`/`O`/`.` and a
confidence value (0–1). If empty cells show high confidence, lighting is too
dim or your color thresholds need adjusting; if tokens show low confidence,
the camera is glaring or the ROI margin is wrong. Press `s` to save a
`vision_debug.png` snapshot for sharing or further analysis.

Headless vision tests (no camera needed) render boards into cluttered scenes
under perspective and dim light. To regression-test your own setup, drop a
frame and its labels into `tests/fixtures/vision/` (see
`tests/test_vision_auto.py`).

## Train

The bundled `neural` checkpoint is distilled from exact solver labels:

```bash
# Supervised distillation from solver-labelled positions
python -m pefforza.agent.train --teacher teacher.npz --epochs 12 --out model.zip

# Optional PPO fine-tuning (plays both colors) against a chosen opponent
python -m pefforza.agent.train --init model.zip --opponent heuristic --timesteps 200000
```

`teacher.npz` comes from `scripts/build_teacher_set.py`, which needs Pascal
Pons' native solver - see [CONTRIBUTING.md](https://github.com/tzii/Pefforza_4/blob/main/CONTRIBUTING.md#regenerating-bundled-data).
Or open `notebooks/04_improve_model.ipynb` for an interactive training loop.

## Evaluate

```bash
# Grade any tier or checkpoint move by move against the exact oracle
python -m pefforza.agent.evaluate --oracle --difficulty impossible
python -m pefforza.agent.evaluate --oracle --model my.zip

# Matches (sides alternate so first-mover bias doesn't mislead you)
python -m pefforza.agent.evaluate --difficulty neural --opponent heuristic --games 100
python -m pefforza.agent.evaluate --model new.zip --opponent model --opponent-model old.zip --games 200
```

## Develop

### Project website

The [project website](https://tzii.github.io/Pefforza_4/) lives in
[`website/`](https://github.com/tzii/Pefforza_4/blob/main/website/README.md).
It opens with a standalone browser Connect Four game, then explains the
project briefly. Requires Node.js 22.13 or later:

```bash
cd website
npm ci
npm run dev
```

Run `npm test`, `npm run typecheck`, `npm run lint`, and `npm run build:pages` in that
directory to validate the Pages export. Website changes on `main` deploy through
the `Project website` GitHub Actions workflow. The browser demo is independent of the full Python
solver and PPO agent; camera and voice features remain in the Python application.

### Python quality gates

Run the quality gates before pushing:

```bash
python -m ruff check .
python -m ruff format --check .
python -m mypy
python -m pytest --cov=pefforza
```

CI runs the same checks on Python 3.10–3.13 (Ubuntu) plus Windows and macOS,
enforces a coverage floor, and smoke-tests the built wheel. Changes are
tracked in [CHANGELOG.md](https://github.com/tzii/Pefforza_4/blob/main/CHANGELOG.md);
pushing a `vX.Y.Z` tag publishes a release (see
[CONTRIBUTING.md](https://github.com/tzii/Pefforza_4/blob/main/CONTRIBUTING.md#releasing)).

## Conventions

Player IDs in the environment use **`1` for the agent's perspective and `2`
for the opponent**. The vision pipeline uses **`1 = Red`, `2 = Yellow`**. When
the AI plays Yellow, translate between the two views with
`pefforza.rules.swap_perspective`.

## License

Released under the [GNU Affero General Public License v3.0 or later](https://github.com/tzii/Pefforza_4/blob/main/LICENSE).
See `LICENSE` for the full text. The bundled opening book and oracle set were
generated with [Pascal Pons' Connect Four solver](https://github.com/PascalPons/connect4)
(AGPL-3.0). John Tromp's Connect-4 database
([UCI #26](https://archive.ics.uci.edu/dataset/26/connect+4),
[doi:10.24432/C59P43](https://doi.org/10.24432/C59P43)), used by the
scorecard and shipped unmodified in `pefforza/scorecard/ground-truth/uci-connect-4/`,
is licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Contributor guidance lives in
[CONTRIBUTING.md](https://github.com/tzii/Pefforza_4/blob/main/CONTRIBUTING.md) and
[AGENTS.md](https://github.com/tzii/Pefforza_4/blob/main/AGENTS.md).
