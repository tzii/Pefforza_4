"""External datasets: one directory each, with a pinned checksum and a license.

Every dataset the scorecard measures against lives in its own directory
under ``pefforza/scorecard/ground-truth/``: a ``README.md`` (source, license,
citation, how it is used), a ``SHA256SUMS`` file in ``sha256sum`` format,
and - when the license allows redistribution - the file itself. Data is
only ever read through :func:`verified_bytes`, so a file that differs from
its recorded checksum is refused instead of being measured.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "ground-truth"


class DatasetError(ValueError):
    """A dataset file is missing, unlisted or does not match its checksum."""


def recorded_sha256(directory: Path, name: str) -> str:
    """The SHA-256 that ``directory/SHA256SUMS`` records for ``name``."""
    sums = directory / "SHA256SUMS"
    try:
        lines = sums.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise DatasetError(f"cannot read {sums}: {exc}") from exc
    for line in lines:
        digest, _, listed = line.strip().partition(" ")
        if listed.lstrip(" *") == name:
            return digest.lower()
    raise DatasetError(f"{name} is not listed in {sums}")


def verified_bytes(path: Path) -> bytes:
    """Contents of ``path``, after checking them against its directory's SHA256SUMS."""
    expected = recorded_sha256(path.parent, path.name)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise DatasetError(f"cannot read {path}: {exc}") from exc
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise DatasetError(f"{path}: SHA-256 {actual} does not match the recorded {expected}")
    return data


__all__ = ["DATA_DIR", "DatasetError", "recorded_sha256", "verified_bytes"]
