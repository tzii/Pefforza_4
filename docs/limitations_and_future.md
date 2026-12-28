# Performance, Limitations, Future Work and Glossary

> 🇮🇹 [Versione italiana](it/limitations_and_future.md)

This module summarizes the performance work in Pefforza, its current
limits, the improvement roadmap, and a glossary of project terms.

---

## 1. Performance and scalability

1. **Bitboards**: `BitPosition` stores a position as two integers (seven bits
   per column, one sentinel bit). Wins, threats and legal moves are a few
   shifts and masks instead of array scans, which makes the `hard` tier an
   order of magnitude faster than the matrix baseline it is pinned to.
2. **Opening book lookup**: the book is a sorted array of 661k canonical keys
   (1.06 MiB compressed, loaded once) covering every AI-line position up to
   ply 17 and every reachable off-book position up to ply 8; a lookup is one
   binary search, answered in well under a millisecond.
3. **Interleaved root proofs**: past the book, `solve_root` gives every
   unresolved root move a geometrically growing node allowance, so a cheap
   winning proof is not starved behind expensive refutations. On the
   oracle's game lines the slowest proof dropped from 9.5 s to under 3 s.
4. **Symmetry-canonical transposition table**: a position and its mirror
   share one fixed-size table entry, packed into parallel integer arrays.
5. **Cached board surface in Pygame**: the static board is pre-rendered
   once per settled move; drop animations only blit that surface plus one
   circle per frame, which removes flicker.
6. **Center-first move ordering**: searches try `[3, 2, 4, 1, 5, 0, 6]` (then
   by winning spots), so alpha-beta cuts the worst branches early.

---

## 2. Known limitations

1. **Off-book positions**: the book covers every position up to ply 8
   (including all 67,557 positions of John Tromp's 8-ply database) and every
   position the `impossible` AI can reach along its own lines up to ply 17.
   If it joins a game in progress past ply 8 off its own lines (e.g. a
   physical board where someone else played plies 9–12), some shallow
   off-book positions may be unprovable within the budget and the move is
   the tactically-safe fallback.
   The README tables, generated from `benchmarks/scorecard.json`, give the
   CI runner's figures, including the held-out set's 3,000 off-book
   positions. Every fallback move is logged at INFO level
   (`impossible: no proof within ... s at ply ...`), so a game shows when
   the tier was not playing a proven move.
2. **Without the compiled search, proofs depend on the CPU**: past the book
   a move is proven only when the proof fits the 3 s budget. With the
   compiled search the slowest game-line move of the oracle set takes 0.019
   s on the CI runner and the slowest held-out move 0.24 s
   (`benchmarks/scorecard.json`). The pure-Python search, used when the
   extension was not built or with `PEFFORZA_PURE_PYTHON=1`, is much slower:
   before 0.7.0 improved the transposition table, one game-line position
   (`444443333147667773`, about 7 ms in C) needed 4.3 s there on a Ryzen 5
   5600X and was lost to the fallback, and 27 of the 1,000 held-out
   positions were lost on the CI runner.
3. **Fastest win past the book needs the compiled search**: after proving a
   win or a loss, `impossible` uses what is left of the move budget to find
   the fastest win or the slowest loss, keeping the proven move on timeout.
   The pure-Python search is too slow for that, so there it stops at the
   win / draw / loss proof: every won game stays won, but not always by the
   shortest route (`strong=True` on `ExactAgent` forces the refinement).
4. **Vision is tested on rendered scenes**: localization and lighting
   adaptation are verified on synthetic boards under perspective, clutter
   and dim light, but the repository has no real webcam photos yet (the
   test suite picks them up automatically once added to
   `tests/fixtures/vision/`).
5. **Localization assumptions**: automatic calibration expects a blue frame
   with at least ~85% of its holes visible; heavy occlusion or an unusual
   board color needs the manual four-click calibration.
6. **Camera or board movement**: automatic re-localization
   (`BoardDetector.relocalize`, enabled by default in `pefforza-physical`,
   disable with `--no-auto-relocalize`) detects shifts and updates the
   perspective matrix automatically whenever the blue frame is visible;
   manual-only or non-blue boards still need a restart if moved.
7. **Neural tier is an imitation**: the CNN is distilled from exact solver
   labels and is far stronger than the old PPO policy, but it is not perfect
   (see the README for its score on the held-out set) and is deliberately
   not wrapped by the tactical safety net, so it shows what the network
   itself learned. It is not graded on the oracle, part of which it was
   trained on: the held-out set shares no position with its training set.
8. **Model start-up**: importing Stable-Baselines3/PyTorch for a `.zip`
   `neural` checkpoint adds about 1-2 s at start. Exporting the checkpoint
   with `python -m pefforza.agent.onnx_export` and passing `--model ...onnx`
   (with the optional `onnx` extra installed) runs inference through
   `onnxruntime` without importing PyTorch.

---

## 3. Roadmap

| Priority | Improvement | Why | Files | Risk |
|:---|:---|:---|:---|:---|
| **P1** | **Real webcam fixtures** | Regression-test vision on real lighting, glare and boards, not just rendered scenes. | `tests/fixtures/vision/` | Low |

Done since the previous roadmap: off-book opening-book coverage through ply 8
(100% of Tromp's 8-ply database), ONNX export and PyTorch-free neural
inference (`pefforza.agent.onnx_export`), perfect play in the browser
(`website/` opening book + bitboard solver), strong solving past the book
(`strong=True`), continuous re-localization, automatic color calibration
(lighting adaptation), automatic board-corner detection, solver-taught
neural training, and an exact opening book.

---

## 4. Glossary

| Term | Meaning | Where |
|:---|:---|:---|
| **Bitboard** | A position encoded as integers, one bit per cell, so game rules become bit operations. | `agent/search/bitboard.py` |
| **Opening book** | A precomputed table of perfect moves for early positions, generated offline by a native solver. | `agent/search/book.py` |
| **Oracle** | Positions with the exact score of every column, used to grade agents move by move. | `agent/oracle.py` |
| **Value-preserving move** | A move that keeps the game-theoretic outcome (won stays won, drawn stays drawn). | `agent/oracle.py` |
| **Exactly optimal move** | A value-preserving move that also wins fastest or loses slowest. | `agent/oracle.py` |
| **Weak / strong solving** | Computing only win/draw/loss vs. the exact distance to the end of the game. | `agent/search/perfect.py` |
| **Transposition table** | A cache of search results keyed by position, shared between move orders that reach the same position. | `agent/search/perfect.py` |
| **Negamax** | Minimax for zero-sum games using max(a, b) = -min(-a, -b). | `agent/minimax.py`, `agent/search/` |
| **Tactical safety net** | Deterministic 1-ply guard: take an immediate win, else block an immediate threat. | `agent/minimax.py` |
| **Distillation** | Training a network to imitate a stronger teacher (here, the exact solver's labels). | `agent/train.py` |
| **PPO** | Proximal Policy Optimization, the reinforcement learning algorithm used for fine-tuning. | `agent/train.py` |
| **Gymnasium** | The maintained successor of OpenAI Gym, the standard RL environment API. | `envs/connect4_env.py` |
| **Perspective warp / homography** | A 3 x 3 transform that maps the tilted camera view of the board to a front-on rectangle. | `vision/board_detector.py` |
| **Hole lattice** | The 6 x 7 grid of hole centers used to locate the board automatically. | `vision/board_detector.py` |
