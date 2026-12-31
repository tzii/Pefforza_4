# Interfacce Pubbliche, Configurazione e Dipendenze

> 🇬🇧 [English version](../interfaces_and_config.md)

Questo modulo documenta tutti i modi di usare Pefforza (CLI/GUI/AR), la
configurazione disponibile e le dipendenze software.

---

## 1. Comandi

Dopo `pip install -e .` (o l'installazione di una wheel) i console script
sono nel `PATH`; gli script nella root funzionano da un checkout dei sorgenti.

| Comando | Scopo | Argomenti principali | Implementazione |
|:---|:---|:---|:---|
| `pefforza-cli` / `python play_cli.py` | Partita testuale nel terminale | `--difficulty` (easy, medium, hard, impossible, neural), `--position MOSSE`, `--voice`, `--model`, `--seed` | [play_cli.py](../../pefforza/cli/play_cli.py) |
| `pefforza-review 4433221` | Analizza le colonne da 1 a 7 a partire da X. Il terminale e la GUI mostrano il codice a fine partita. Solo un peggioramento dimostrato del risultato conta come errore. | `--seconds` per mossa (predefinito 0,1, massimo 10). Le mosse oltre il limite restano irrisolte. | [review.py](../../pefforza/cli/review.py) |
| `pefforza-gui` / `python play_gui.py` | Gioca con suggerimenti e lezioni o annulla una mossa. Con `--position 44` riprovi la terza mossa come X. | `--difficulty`, `--lessons` oppure `--position MOSSE`, `--no-animate`, `--model`, `--seed` | [play_gui.py](../../pefforza/cli/play_gui.py) |
| `pefforza-physical` / `python play_physical.py` | Assistente AR per scacchiera fisica | `--difficulty`, `--ai-color` (red, yellow), `--camera`, `--watch`, `--stable-frames`, `--voice`/`--no-voice`, `--auto-relocalize`/`--no-auto-relocalize`, `--model`, `--seed` | [play_physical.py](../../pefforza/cli/play_physical.py) |
| `python main.py` | Assistente AR continuo (= `pefforza-physical --watch --voice --ai-color yellow`) | qualsiasi argomento di `pefforza-physical`, es. `--no-voice` | [main.py](../../main.py) |
| `python -m pefforza.vision.diagnose` | Diagnostica visiva live | `--camera`, `--flip` | [diagnose.py](../../pefforza/vision/diagnose.py) |
| `python -m pefforza.scorecard` | Tutte le affermazioni misurate in un unico `scorecard.json`; `compare PRIMA DOPO` fallisce sulle regressioni; `render README.md` rigenera la tabella di forza | `--profile` (full, smoke), `--out`; `compare`, `render --scorecard --check` | [scorecard/](../../pefforza/scorecard/) |
| `python -m pefforza.agent.evaluate` | Partite, confronto tra livelli, oracolo | `--difficulty`, `--model`, `--opponent` (random, heuristic, minimax, self, model, hard, impossible, neural), `--games`, `--oracle`, `--oracle-set` (oracle, heldout), `--oracle-file`, `--oracle-source` (all, line, random), `--oracle-stride` | [evaluate.py](../../pefforza/agent/evaluate.py) |
| `python -m pefforza.agent.train` | Distillazione dal solver o training PPO | `--teacher`, `--epochs`, `--out`; PPO: `--timesteps`, `--iterations`, `--opponent` (random, heuristic, hard), `--init` | [train.py](../../pefforza/agent/train.py) |
| `python -m pefforza.agent.onnx_export` | Esporta un checkpoint SB3 `.zip` in `.onnx` per inferenza senza PyTorch | `--model`, `--out`, `--opset` | [onnx_export.py](../../pefforza/agent/onnx_export.py) |
| `python scripts/build_opening_book.py` | Rigenera l'opening book (solver nativo) | `--solver`, `--max-ply`, `--all-ply`, `--base` | [script](../../scripts/build_opening_book.py) |
| `python scripts/build_oracle_set.py` | Rigenera l'insieme dell'oracolo | `--solver`, `--seed` | [script](../../scripts/build_oracle_set.py) |
| `python scripts/build_teacher_set.py` | Genera i dati di distillazione | `--solver`, `--games`, `--out` | [script](../../scripts/build_teacher_set.py) |
| `python scripts/benchmark_search.py` | Benchmark dei motori di ricerca | vedi `--help` | [script](../../scripts/benchmark_search.py) |

### Analisi e ripetizione di una mossa

A fine partita nella GUI, premi `T` per riprovare la prima mossa in cui il
solver ha dimostrato che X ha perso una vittoria o un pareggio. La GUI elenca
le eventuali mosse precedenti di X rimaste irrisolte. Se annulli una mossa,
ricominci la partita o cambi modalità, l'analisi si interrompe.

`pefforza-review` esamina entrambi i giocatori e accetta anche partite parziali.
Due mosse vincenti sono equivalenti anche se una porta alla vittoria più tardi.
Sia la GUI sia il terminale accettano `--position` con una sequenza valida che
termina dopo una mossa di O a partita ancora aperta.

### Comandi dell'assistente fisico

| Tasto | Effetto |
|:---|:---|
| INVIO / `a` (calibrazione) | Conferma la scacchiera rilevata automaticamente |
| Click del mouse (calibrazione) | Imposta a mano i quattro angoli, in qualsiasi ordine |
| SPAZIO | Analizza la scacchiera corrente (modalità su richiesta) |
| `r` | Azzera il tracciamento (nuova storia) |
| `q` | Esci |

---

## 2. Configurazione e ambiente

| Impostazione | Dove | Default | Descrizione |
|:---|:---|:---|:---|
| `PEFFORZA_TTS_BACKEND` | Variabile d'ambiente | vuota (usa `pyttsx3`) | `null` forza il `NullBackend` silenzioso. |
| `PEFFORZA_PURE_PYTHON` | Variabile d'ambiente | vuota (ricerca compilata se presente) | `1` forza la ricerca in Python puro, il riferimento del nucleo compilato (più lenta; `impossible` sonda allora i ply sotto il 14 per soli 50 ms). |
| `SDL_VIDEODRIVER` | Variabile d'ambiente | default di piattaforma | `dummy` esegue Pygame senza finestra (usato dai test). |
| `ROWS`, `COLS`, `WIN_LENGTH` | [constants.py](../../pefforza/constants.py) | `6`, `7`, `4` | Geometria del tabellone; solo da codice. |
| `DEFAULT_MODEL_PATH` | [constants.py](../../pefforza/constants.py) | `pefforza/agent/models/notebook_model.zip` | Checkpoint neurale incluso. |
| `IMPOSSIBLE_TIME_BUDGET` | [difficulty.py](../../pefforza/agent/difficulty.py) | `3.0` s | Tempo massimo di una mossa di `impossible` oltre l'opening book, misurato sull'intera mossa. |
| `DEADLINE_MARGIN` | [difficulty.py](../../pefforza/agent/difficulty.py) | `0.05` s | Quanto prima della fine del budget si ferma la ricerca della dimostrazione (al massimo un quarto del budget), così l'intera mossa vi rientra. |
| `HARD_BITBOARD_DEPTH` | [difficulty.py](../../pefforza/agent/difficulty.py) | `8` | Profondità di ricerca del livello `hard`. |
| `HARD_BOOK_PLIES` | [difficulty.py](../../pefforza/agent/difficulty.py) | `8` | Ultimo ply che il livello `hard` gioca dall'opening book. |
| `DEFAULT_BOOK_PATH` | [search/book.py](../../pefforza/agent/search/book.py) | `pefforza/agent/data/opening_book.xz` | Book mancante o corrotto: warning e ripiego sulla ricerca. |
| `ColorProfile` | [board_detector.py](../../pefforza/vision/board_detector.py) | bande HSV per luce da interni | Soglie per detector; adattate durante il gioco. |

---

## 3. Dipendenze

Tutto gira in locale; nessun servizio cloud.

| Dipendenza | Uso | Importanza | Se rimossa |
|:---|:---|:---|:---|
| `numpy` | Tutti gli array di gioco, lookup del book | Critica | Non funziona nulla. |
| `opencv-python` | Camera, localizzazione, warp, classificazione HSV, overlay | Critica per l'AR | Niente modalità fisica; CLI e GUI funzionano. |
| `stable-baselines3` (+ PyTorch) | Inferenza e addestramento `PPO` del livello `neural` | Alta | `neural` ripiega sull'euristica; niente addestramento. |
| `gymnasium` | `Connect4Env` | Alta | Nessun ambiente per l'addestramento. |
| `pygame` | Rendering della GUI e animazioni | Alta | Niente GUI; la CLI funziona. |
| `pyttsx3` | Sintesi vocale offline | Media | Niente voce (fail-soft). |

Solo sviluppo: `pytest`, `pytest-cov`, `ruff`, `mypy`. La generazione offline
dei dati richiede inoltre il solver nativo di Pascal Pons (AGPL-3.0); vedi
[scripts/native_solver.py](../../scripts/native_solver.py).
