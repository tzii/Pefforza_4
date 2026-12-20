"""Export browser geometry and rule conformance cases from the Python source of truth.

Run from the repository root after installing Pefforza: python scripts/export_web_game.py.
The checked-in export allows the website to build independently with only Node.js.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from pefforza.agent.oracle import load_oracle_positions
from pefforza.agent.search import BitPosition, default_book
from pefforza.constants import AI_PLAYER, COLS, EMPTY, HUMAN_PLAYER, ROWS, WIN_LENGTH
from pefforza.rules import available_columns, check_winner, empty_board, next_open_row

WEB_BOOK_MAX_PLY = 11


def _to_base36(n: int) -> str:
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    if n == 0:
        return "0"
    out = []
    while n:
        n, r = divmod(n, 36)
        out.append(digits[r])
    return "".join(reversed(out))


def _export_opening_book(target: Path) -> int:
    book = default_book()
    assert book is not None, "bundled opening book is missing"
    entries: dict[int, int] = {}
    queue = [BitPosition.empty()] + [BitPosition.from_moves([c]) for c in range(COLS)]
    seen = {p.canonical_key for p in queue}
    idx = 0
    while idx < len(queue):
        pos = queue[idx]
        idx += 1
        if pos.moves > WEB_BOOK_MAX_PLY:
            continue
        entry = book.lookup(pos)
        if entry is None:
            continue
        key = pos.canonical_key
        # Store the move in canonical orientation (same convention as OpeningBook).
        move = entry.move if pos.key == key else COLS - 1 - entry.move
        entries[key] = move
        after = pos.played(entry.move)
        if after.previous_player_won or after.is_full:
            continue
        for reply in range(COLS):
            if not after.can_play(reply):
                continue
            child = after.played(reply)
            if child.previous_player_won or child.is_full or child.moves > WEB_BOOK_MAX_PLY:
                continue
            ck = child.canonical_key
            if ck not in seen:
                seen.add(ck)
                queue.append(child)

    sorted_keys = sorted(entries)
    deltas: list[str] = []
    prev = 0
    moves_chars: list[str] = []
    for k in sorted_keys:
        deltas.append(_to_base36(k - prev))
        prev = k
        moves_chars.append(str(entries[k]))
    payload = {
        "maxPly": WEB_BOOK_MAX_PLY,
        "deltas": ",".join(deltas),
        "moves": "".join(moves_chars),
    }
    (target / "opening-book.json").write_text(json.dumps(payload), encoding="utf-8")
    return len(sorted_keys)


def _export_solver_cases(test_target: Path) -> int:
    """Export endgame oracle positions for verifying the browser exact solver."""
    positions = [p for p in load_oracle_positions() if p.source == "line" and len(p.moves) >= 24][
        :24
    ]
    exported = []
    for pos in positions:
        bp = BitPosition.from_moves(pos.moves)
        # Convert to browser board convention (ai=1 is the side to move, human=2 is opponent).
        board = bp.to_board()
        if bp.to_move == 2:
            # Swap 1 and 2 so AI_PLAYER (1) is to move in the browser board.
            swapped = board.copy()
            swapped[board == 1] = 2
            swapped[board == 2] = 1
            board = swapped
        exported.append(
            {
                "moves": list(pos.moves),
                "board": board.ravel().tolist(),
                "scores": list(pos.scores),
            }
        )
    (test_target / "python-solver.json").write_text(json.dumps(exported), encoding="utf-8")
    return len(exported)


def main() -> None:
    target = Path(__file__).resolve().parents[1] / "website" / "lib"
    target.mkdir(parents=True, exist_ok=True)
    windows = []
    for dr, dc in [(0, 1), (1, 0), (1, 1), (-1, 1)]:
        for row in range(ROWS):
            for col in range(COLS):
                cells = [(row + i * dr, col + i * dc) for i in range(WIN_LENGTH)]
                if all(0 <= r < ROWS and 0 <= c < COLS for r, c in cells):
                    windows.append([r * COLS + c for r, c in cells])
    geometry = {
        "rows": ROWS,
        "cols": COLS,
        "winLength": WIN_LENGTH,
        "empty": EMPTY,
        "ai": AI_PLAYER,
        "human": HUMAN_PLAYER,
        "windows": windows,
    }
    (target / "geometry.json").write_text(json.dumps(geometry), encoding="utf-8")

    rng = random.Random(704)
    cases = []
    for _ in range(100):
        board = empty_board()
        player = HUMAN_PLAYER
        while True:
            legal = available_columns(board)
            winner = check_winner(board)
            cases.append({"board": board.ravel().tolist(), "legal": legal, "winner": winner})
            if winner or not legal:
                break
            col = rng.choice(legal)
            board[next_open_row(board, col), col] = player
            player = AI_PLAYER if player == HUMAN_PLAYER else HUMAN_PLAYER
    test_target = target.parent / "tests"
    test_target.mkdir(exist_ok=True)
    (test_target / "python-rules.json").write_text(json.dumps(cases), encoding="utf-8")
    book_count = _export_opening_book(target)
    solver_count = _export_solver_cases(test_target)
    print(
        f"Exported geometry, {len(cases)} rule positions, {book_count} opening-book entries "
        f"(<= ply {WEB_BOOK_MAX_PLY}), and {solver_count} exact solver test positions."
    )


if __name__ == "__main__":
    main()
