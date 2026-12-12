"""External datasets: one directory each, with a pinned checksum and a license.

Every dataset the scorecard measures against has its own directory under
``pefforza/scorecard/ground-truth/``: a ``README.md`` (source, license,
citation, how it is used), a ``LICENSE.md`` notice and a ``SHA256SUMS``
file in ``sha256sum`` format. When the license allows redistribution the
data ships next to them; otherwise :func:`fetch` downloads it into a local
cache. Either way it is only ever read through :func:`verified_bytes`, so a
file that differs from its recorded checksum is refused instead of being
measured.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "ground-truth"
CACHE_ENV = "PEFFORZA_CACHE_DIR"
_USER_AGENT = "pefforza-scorecard"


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


def _check(data: bytes, expected: str, origin: object) -> bytes:
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise DatasetError(f"{origin}: SHA-256 {actual} does not match the recorded {expected}")
    return data


def verified_bytes(path: Path, sums_dir: Path | None = None) -> bytes:
    """Contents of ``path``, checked against ``SHA256SUMS`` in ``sums_dir``.

    ``sums_dir`` defaults to the file's own directory (data shipped with the
    package); downloaded data is checked against its dataset directory.
    """
    expected = recorded_sha256(path.parent if sums_dir is None else sums_dir, path.name)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise DatasetError(f"cannot read {path}: {exc}") from exc
    return _check(data, expected, path)


def cache_root() -> Path:
    """Where downloaded datasets are kept: ``$PEFFORZA_CACHE_DIR`` or the OS cache."""
    override = os.environ.get(CACHE_ENV)
    if override:
        return Path(override)
    # `sys.platform` branches, so mypy skips the ones that cannot run here.
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        root = base / "pefforza" / "cache"
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Caches" / "pefforza"
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "pefforza"
    return root


def fetch(dataset: Path, name: str, url: str, *, cache: Path | None = None) -> bytes:
    """The verified contents of ``name``, downloading it from ``url`` if not cached.

    ``dataset`` is the dataset's directory under ``ground-truth/`` (it holds
    the ``SHA256SUMS`` the download must match). The checksum, not the
    transport, guarantees integrity, so plain HTTP is acceptable.
    """
    expected = recorded_sha256(dataset, name)
    folder = (cache_root() if cache is None else cache) / dataset.name
    target = folder / name
    if target.is_file():
        data = target.read_bytes()
        if hashlib.sha256(data).hexdigest() == expected:
            return data
        logger.warning("cached %s does not match its checksum; downloading it again", target)
    logger.info("downloading %s", url)
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 - fixed URL
            data = response.read()
    except OSError as exc:
        raise DatasetError(f"cannot download {url}: {exc}") from exc
    _check(data, expected, url)
    folder.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(data)
    os.replace(partial, target)
    return data


__all__ = [
    "CACHE_ENV",
    "DATA_DIR",
    "DatasetError",
    "cache_root",
    "fetch",
    "recorded_sha256",
    "verified_bytes",
]
