# Pascal Pons' Connect Four solver benchmark (6 x 1,000 positions)

The test set of Pascal Pons' tutorial *Solving Connect 4: how to build a
perfect AI*, part 2 "Test protocol":
<http://blog.gamesolver.org/solving-connect-four/02-test-protocol/>.
Six files of 1,000 positions each. Each line is a position, written as the
columns played from the start (1 is the leftmost column), and its exact
score for the side to move: positive wins, 0 draws, negative loses, and
the magnitude counts how early the game ends.

| File | Name | Moves played | Moves remaining |
|---|---|---|---|
| `Test_L3_R1` | End-Easy | more than 28 | fewer than 14 |
| `Test_L2_R1` | Middle-Easy | 15 to 28 | fewer than 14 |
| `Test_L2_R2` | Middle-Medium | 15 to 28 | 14 to 27 |
| `Test_L1_R1` | Begin-Easy | 14 or fewer | fewer than 14 |
| `Test_L1_R2` | Begin-Medium | 14 or fewer | 14 to 27 |
| `Test_L1_R3` | Begin-Hard | 14 or fewer | 28 or more |

## Not redistributed

The files carry no license (the site says "© 2019 Pascal Pons"), so
Pefforza does **not** include them. `SHA256SUMS` pins the exact bytes, as
downloaded on 2026-12-11 from `http://blog.gamesolver.org/data/<file>`.
`pefforza.scorecard.datasets.fetch` downloads them on first use into a
local cache and refuses any file whose SHA-256 differs:

- the cache is `$PEFFORZA_CACHE_DIR/pons-benchmark/` if that variable is set;
- otherwise `%LOCALAPPDATA%\pefforza\cache\` on Windows,
  `~/Library/Caches/pefforza/` on macOS, and `$XDG_CACHE_HOME/pefforza/` or
  `~/.cache/pefforza/` elsewhere.

The site's HTTPS certificate does not match its domain, so the download
uses plain HTTP. Integrity comes from the pinned checksums, not from the
transport. CI keeps the files in its cache, keyed on `SHA256SUMS`.

## How Pefforza uses it

`python -m pefforza.scorecard` checks:

- **the exact solver:** it must reproduce every expected score it proves,
  with the time per set (`pons.<set>.*`). Proofs that do not finish
  within the `impossible` move budget are counted, not hidden;
- **the opening book:** its score must equal the expected one for every
  benchmark position it holds (`pons.book.exact_match`).

The expected scores come from Pons' own work, and Pefforza's book and
oracle were generated with Pons' solver (`scripts/native_solver.py`). So
agreement with this set is a check against an independently published
reference, but not against an independent author. John Tromp's database
(`../uci-connect-4/`) is the independent one.
