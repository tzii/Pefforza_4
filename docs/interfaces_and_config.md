# Public Interfaces, Configuration and Dependencies

> 🇮🇹 [Versione italiana](it/interfaces_and_config.md)

This module documents every way to drive Pefforza (CLI/GUI/AR), the
available configuration and the software dependencies.

---

## 1. Commands

After `pip install -e .` (or a wheel install) the console scripts are on the
`PATH`; the repo-root scripts work from a source checkout.

| Command | Purpose | Key arguments | Implementation |
|:---|:---|:---|:---|
| `pefforza-cli` / `python play_cli.py` | Text game in the terminal | `--difficulty` (easy, medium, hard, impossible, neural), `--position MOVES`, `--voice`, `--model`, `--seed` | [play_cli.py](../pefforza/cli/play_cli.py) |
| `pefforza-review 4433221` | Review columns 1–7 from X onwards. The CLI and GUI show the code at game end. Only a proven change of outcome counts as a mistake. | `--seconds` per turn (default 0.1, up to 10). Timeouts are marked unresolved. | [review.py](../pefforza/cli/review.py) |
| `pefforza-gui` / `python play_gui.py` | Play with undo, hints or lessons. Use `--position 44` to retry move 3 as X. | `--difficulty`, either `--lessons` or `--position MOVES`, `--no-animate`, `--model`, `--seed` | [play_gui.py](../pefforza/cli/play_gui.py) |
| `pefforza-physical` / `python play_physical.py` | AR assistant for a physical board | `--difficulty`, `--ai-color` (red, yellow), `--camera`, `--watch`, `--stable-frames`, `--voice`/`--no-voice`, `--auto-relocalize`/`--no-auto-relocalize`, `--model`, `--seed` | [play_physical.py](../pefforza/cli/play_physical.py) |
| `python main.py` | Continuous AR assistant (= `pefforza-physical --watch --voice --ai-color yellow`) | any `pefforza-physical` argument, e.g. `--no-voice` | [main.py](../main.py) |
| `python -m pefforza.vision.diagnose` | Live vision diagnostics | `--camera`, `--flip` | [diagnose.py](../pefforza/vision/diagnose.py) |
| `python -m pefforza.scorecard` | Every measured claim in one `scorecard.json`; `compare BEFORE AFTER` fails on regressions; `render README.md` regenerates the strength table | `--profile` (full, smoke), `--out`; `compare`, `render --scorecard --check` | [scorecard/](../pefforza/scorecard/) |
| `python -m pefforza.agent.evaluate` | Matches, tier comparison, oracle grading | `--difficulty`, `--model`, `--opponent` (random, heuristic, minimax, self, model, hard, impossible, neural), `--games`, `--oracle`, `--oracle-set` (oracle, heldout), `--oracle-file`, `--oracle-source` (all, line, random), `--oracle-stride` | [evaluate.py](../pefforza/agent/evaluate.py) |
| `python -m pefforza.agent.train` | Solver distillation or PPO training | `--teacher`, `--epochs`, `--out`; PPO: `--timesteps`, `--iterations`, `--opponent` (random, heuristic, hard), `--init` | [train.py](../pefforza/agent/train.py) |
| `python -m pefforza.agent.onnx_export` | Export an SB3 `.zip` checkpoint to `.onnx` for PyTorch-free inference | `--model`, `--out`, `--opset` | [onnx_export.py](../pefforza/agent/onnx_export.py) |
| `python scripts/build_opening_book.py` | Regenerate the opening book (native solver) | `--solver`, `--max-ply`, `--all-ply`, `--base` | [script](../scripts/build_opening_book.py) |
| `python scripts/build_oracle_set.py` | Regenerate the oracle set | `--solver`, `--seed` | [script](../scripts/build_oracle_set.py) |
| `python scripts/build_teacher_set.py` | Generate distillation data | `--solver`, `--games`, `--out` | [script](../scripts/build_teacher_set.py) |
| `python scripts/benchmark_search.py` | Search-engine benchmarks | see `--help` | [script](../scripts/benchmark_search.py) |

### Review and retry

After a desktop game, press `T` to replay the earliest move where the solver
proved that X gave up a win or draw. The desktop lists earlier unresolved X
moves. Undo, restarting and switching modes cancel the review.

`pefforza-review` checks both players and accepts partial games. Equally good
moves count alike even if they win at different speeds. Both games accept
`--position` with a legal sequence ending on O's move, before the game ends.

### Physical assistant controls

| Key | Effect |
|:---|:---|
| ENTER / `a` (calibration) | Accept the automatically detected board |
| Mouse clicks (calibration) | Set the four corners manually, any order |
| SPACE | Analyze the current board (on-demand mode) |
| `r` | Reset board tracking (start a new history) |
| `q` | Quit |

---

## 2. Configuration and environment

| Setting | Where | Default | Description |
|:---|:---|:---|:---|
| `PEFFORZA_TTS_BACKEND` | Environment variable | empty (use `pyttsx3`) | `null` forces the silent `NullBackend`. |
| `SDL_VIDEODRIVER` | Environment variable | platform default | `dummy` runs Pygame headless (used by the tests). |
| `PEFFORZA_PURE_PYTHON` | Environment variable | empty (compiled search when built) | `1` forces the pure-Python search, the compiled core's reference (slower; `impossible` then probes plies below 14 for 50 ms only). |
| `ROWS`, `COLS`, `WIN_LENGTH` | [constants.py](../pefforza/constants.py) | `6`, `7`, `4` | Board geometry; code-only. |
| `DEFAULT_MODEL_PATH` | [constants.py](../pefforza/constants.py) | `pefforza/agent/models/notebook_model.zip` | Bundled neural checkpoint. |
| `IMPOSSIBLE_TIME_BUDGET` | [difficulty.py](../pefforza/agent/difficulty.py) | `3.0` s | Longest an `impossible` move may take past the opening book, measured around the whole move. |
| `DEADLINE_MARGIN` | [difficulty.py](../pefforza/agent/difficulty.py) | `0.05` s | How early the proof search stops before the move budget ends (at most a quarter of the budget), so the whole move fits it. |
| `HARD_BITBOARD_DEPTH` | [difficulty.py](../pefforza/agent/difficulty.py) | `8` | Search depth of the `hard` tier. |
| `HARD_BOOK_PLIES` | [difficulty.py](../pefforza/agent/difficulty.py) | `8` | Last ply the `hard` tier plays from the opening book. |
| `DEFAULT_BOOK_PATH` | [search/book.py](../pefforza/agent/search/book.py) | `pefforza/agent/data/opening_book.xz` | Missing or corrupt book: warning, search fallback. |
| `ColorProfile` | [board_detector.py](../pefforza/vision/board_detector.py) | indoor-lighting HSV bands | Per-detector thresholds; adapted at runtime. |

---

## 3. Dependencies

Everything runs locally; no cloud service is used.

| Dependency | Usage | Importance | If removed |
|:---|:---|:---|:---|
| `numpy` | All board arrays, book lookup | Critical | Nothing works. |
| `opencv-python` | Camera, board localization, warp, HSV classification, overlays | Critical for AR | No physical-board mode; CLI and GUI still work. |
| `stable-baselines3` (+ PyTorch) | `PPO` inference and training for the `neural` tier | High | `neural` falls back to the heuristic; training unavailable. |
| `gymnasium` | `Connect4Env` | High | No environment for training. |
| `pygame` | GUI rendering and animations | High | No GUI; CLI still works. |
| `pyttsx3` | Offline speech | Medium | No speech (fail-soft). |

Dev-only: `pytest`, `pytest-cov`, `ruff`, `mypy`. Offline data generation
additionally needs Pascal Pons' native solver (AGPL-3.0); see
[scripts/native_solver.py](../scripts/native_solver.py).
