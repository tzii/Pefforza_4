# Connect-4 opening database (UCI Machine Learning Repository #26)

John Tromp's database of every legal 8-ply Connect Four position in which
neither player has won yet and the next move is not forced, labelled with
the game-theoretic value for the first player (`x`, who is to move):
67,557 positions, 44,473 `win`, 16,635 `loss` and 6,449 `draw`.

| | |
|---|---|
| Creator | John Tromp |
| Donated | 4 February 1995 |
| Source | <https://archive.ics.uci.edu/dataset/26/connect+4> |
| DOI | [10.24432/C59P43](https://doi.org/10.24432/C59P43) |
| License | [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode) - see [`LICENSE.md`](LICENSE.md) |
| File | `connect+4.zip`, downloaded from the source page on 2026-12-11 |
| SHA-256 | `81cc51ce1556f1f927bf0d6f3f16f61e277bb8647c5a49426d272b792a30a205` (also in [`SHA256SUMS`](SHA256SUMS)) |

**Cite as:** Tromp, J. (1995). Connect-4 [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C59P43.

## Not modified

`connect+4.zip` is the archive exactly as the UCI repository serves it;
nothing in it has been changed, added or removed. It holds `Index`,
`connect-4.names` (the original description) and `connect-4.data.Z` (the
data, Unix `compress` format). Pefforza decompresses it in memory with
`pefforza.scorecard.tromp.unlzw` and verifies the SHA-256 above before
every use, so a changed archive fails loudly instead of being measured.

## How Pefforza uses it

`python -m pefforza.scorecard` treats it as ground truth the project did not
generate (`pefforza/scorecard/tromp.py`):

- **Move generation**: Pefforza's own rules must produce exactly this set of
  positions, up to mirror symmetry (`tromp.positions_match_rules`).
- **Opening book**: every book entry for one of these positions must carry
  the labelled win/draw/loss (`tromp.book.wdl_match`).
- **Exact solver**: on a fixed sample, the solver's proven win/draw/loss
  must match the label (`tromp.solver.*`), and proofs that do not finish
  within the move budget are counted, not hidden.
- **Moves**: walking back from the labels with the rules alone gives every
  move's win/draw/loss in 12,574 earlier positions; the tiers' moves there
  must keep the value (`tromp.moves.*`).

In the attribute order of `connect-4.names`, `a1..a6` is the first column
from the bottom up, then `b1..b6`, and so on.
