"""Reduce the neural tier's training set to its canonical keys (for leakage checks).

``teacher.npz`` (from ``scripts/build_teacher_set.py``) is too large to
commit, but checking that an evaluation set is held out only needs the
positions' identities. This writes their sorted canonical keys - a position
and its mirror share one - to ``pefforza/agent/data/neural_training_keys.xz``
together with the SHA-256 of the ``.npz`` they came from and of the model
trained on it (by default the bundled one). Regenerate it whenever the
bundled model is retrained.

Usage::

    python scripts/build_training_keys.py --teacher teacher.npz
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from pefforza.constants import DEFAULT_MODEL_PATH
from pefforza.scorecard.leakage import (
    DEFAULT_TRAINING_KEYS_PATH,
    canonical_keys_of_boards,
    save_keys,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--teacher", type=Path, required=True, help="teacher.npz used for training.")
    p.add_argument(
        "--model",
        type=Path,
        default=Path(DEFAULT_MODEL_PATH),
        help="The model trained on it (default: the bundled checkpoint).",
    )
    p.add_argument("--out", type=Path, default=DEFAULT_TRAINING_KEYS_PATH)
    args = p.parse_args(argv)

    digest = hashlib.sha256(args.teacher.read_bytes()).hexdigest()
    model = hashlib.sha256(args.model.read_bytes()).hexdigest()
    with np.load(args.teacher) as data:
        boards = data["boards"]
    count = save_keys(
        args.out, canonical_keys_of_boards(boards), source_sha256=digest, model_sha256=model
    )
    print(f"{len(boards)} positions, {count} canonical keys, from {args.teacher} (sha256 {digest})")
    print(f"model {args.model} (sha256 {model})")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
