"""Parse mood-tagged narration scripts. Pure Python: no torch, so it is fast to test."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

SETTINGS = ("exaggeration", "cfg", "temperature")
MOODS = {
    #            exaggeration, cfg (lower = slower, weightier), temperature
    "calm":     (0.30, 0.55, 0.7),
    "normal":   (0.50, 0.50, 0.8),
    "serious":  (0.45, 0.40, 0.7),
    "dramatic": (0.80, 0.30, 0.8),
    "intense":  (1.05, 0.25, 0.8),
}
# Ranges Chatterbox accepts without producing garbage; outside them it either errors or babbles.
LIMITS = {"exaggeration": (0.0, 2.0), "cfg": (0.0, 1.0), "temperature": (0.05, 5.0)}
MAX_PAUSE = 30.0
BLANK_PAUSE = 0.6   # silence for a blank line


class ScriptError(ValueError):
    """A problem in the script, with the line number it was found on."""

    def __init__(self, line: int, msg: str):
        super().__init__(f"line {line}: {msg}")
        self.line = line


@dataclass(frozen=True)
class Pause:
    seconds: float
    line: int = 0


@dataclass(frozen=True)
class Say:
    text: str
    mood: dict = field(hash=False)
    line: int = 0


def _mood(name: str) -> dict:
    return dict(zip(SETTINGS, MOODS[name]))


def _number(n: int, what: str, raw: str) -> float:
    try:
        return float(raw)
    except ValueError:
        raise ScriptError(n, f"{what} must be a number, got {raw!r}") from None


def parse_text(text: str) -> list[Pause | Say]:
    """Turn a script into a list of Pause and Say segments.

    Raises ScriptError for anything it cannot understand, so a typo is caught
    before minutes of GPU time are spent on the lines above it.
    """
    segs: list[Pause | Say] = []
    mood = _mood("normal")
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if line.startswith("#"):
            continue
        if not line:
            segs.append(Pause(BLANK_PAUSE, n))
            continue
        m = re.match(r"^\[([^\]]+)\]\s*(.*)$", line)
        body = line
        if m:
            tag, body = m.group(1).strip().lower(), m.group(2).strip()
            if tag == "pause" or tag.startswith("pause "):
                parts = tag.split()
                if len(parts) > 2:
                    raise ScriptError(n, f"[{tag}]: use [pause N], e.g. [pause 1.5]")
                secs = _number(n, "pause length", parts[1]) if len(parts) > 1 else 1.0
                if not 0 <= secs <= MAX_PAUSE:
                    raise ScriptError(n, f"pause must be 0-{MAX_PAUSE:g} seconds, got {secs:g}")
                segs.append(Pause(secs, n))
            elif tag in MOODS:
                mood = _mood(tag)
            else:
                pairs = re.findall(r"(\w+)\s*=\s*(\S+)", tag)
                if not pairs:
                    raise ScriptError(n, f"unknown tag [{tag}]. Moods: {', '.join(MOODS)}, or [pause N]")
                mood = dict(mood)
                for k, v in pairs:
                    if k not in LIMITS:
                        raise ScriptError(n, f"unknown setting '{k}' (use {', '.join(SETTINGS)})")
                    x = _number(n, k, v)
                    lo, hi = LIMITS[k]
                    if not lo <= x <= hi:
                        raise ScriptError(n, f"{k} must be between {lo:g} and {hi:g}, got {x:g}")
                    mood[k] = x
        if body:
            segs.append(Say(body, dict(mood), n))
    return segs


def parse(path: str) -> list[Pause | Say]:
    with open(path, encoding="utf-8") as f:
        return parse_text(f.read())
