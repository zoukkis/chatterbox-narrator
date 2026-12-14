"""On-disk cache of rendered lines, so re-runs only generate what changed.

A 40-line script can take many minutes to render. Without a cache, a crash on
line 38, or fixing one word, means rendering all 40 again. Each line is stored
under a key made of everything that affects its audio: the text, its settings,
the seed, the voice reference, the device and the Chatterbox version.
"""
from __future__ import annotations

import hashlib
import json
import os
from importlib import metadata
from pathlib import Path


def default_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "chatterbox-narrator"


def file_digest(path: str | None) -> str:
    if not path:
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def engine_version() -> str:
    try:
        return metadata.version("chatterbox-tts")
    except metadata.PackageNotFoundError:
        return "unknown"


def line_seed(base: int, text: str) -> int:
    """Seed for one line, derived from its text rather than its position.

    Inserting or deleting a line then leaves every other line's take, and its
    cache entry, unchanged.
    """
    digest = hashlib.sha256(text.encode()).digest()
    return (base + int.from_bytes(digest[:4], "big")) % (2**31)


def line_key(text: str, mood: dict, seed: int, voice_digest: str, device: str, engine: str) -> str:
    raw = json.dumps([text, sorted(mood.items()), seed, voice_digest, device, engine])
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


class LineCache:
    def __init__(self, root: Path | None):
        self.root = root

    def path(self, key: str) -> Path | None:
        return self.root / f"{key}.pt" if self.root else None

    def load(self, key: str):
        """Return (wav, sample_rate), or None if the line is not cached."""
        import torch

        p = self.path(key)
        if p is None or not p.exists():
            return None
        try:
            entry = torch.load(p, weights_only=True)
            return entry["wav"], int(entry["sr"])
        except Exception:  # truncated or from an incompatible torch: just re-render
            return None

    def save(self, key: str, wav, sr: int) -> None:
        import torch

        p = self.path(key)
        if p is None:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        torch.save({"wav": wav, "sr": sr}, tmp)
        tmp.replace(p)  # atomic: a crash mid-write never leaves a bad entry
