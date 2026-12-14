"""Narrate a marked-up script with Chatterbox, changing the mood line by line.

Usage:
  chatterbox-narrate script.txt out.wav [--voice reference.wav] [--seed 42] [--device cuda|cpu]

Script format (one segment per line):
  [calm] The city was quiet that night.
  [dramatic] But something was waking up.
  [pause 1.5]
  [intense] Run.
  [exaggeration=0.9 cfg=0.2] Custom settings work too.
  # lines starting with # are comments

A line without a tag keeps the previous mood. A blank line adds a short pause.

Each rendered line is cached, so running again after an edit or a crash only
generates the lines that changed. Use --no-cache to always render everything.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from chatterbox_narrator.cache import LineCache, default_dir, engine_version, file_digest, line_key, line_seed
from chatterbox_narrator.script import MOODS, Pause, Say, ScriptError, parse

GAP = 0.35          # silence between segments (seconds)


def render(segs, get_model, *, seed: int, voice_digest: str, device: str, cache: LineCache,
           engine: str = "", log=print):
    """Generate every Say segment (or take it from the cache) and join them with pauses.

    get_model is called only if some line is not cached, so a fully cached re-run
    never loads the multi-GB model.
    """
    import numpy as np
    import torch

    says = [s for s in segs if isinstance(s, Say)]
    total, model, sr, hits, wavs = len(says), None, None, 0, {}
    for i, s in enumerate(says, 1):
        m = s.mood
        ls = line_seed(seed, s.text)
        key = line_key(s.text, m, ls, voice_digest, device, engine)
        hit = cache.load(key)
        if hit is not None and sr not in (None, hit[1]):
            hit = None  # rendered at another sample rate: can't be joined
        if hit is not None:
            log(f"[{i}/{total}] cached  {s.text}", flush=True)
            wav, sr = hit
            hits += 1
        else:
            log(f"[{i}/{total}] exag={m['exaggeration']:.2f} cfg={m['cfg']:.2f}  {s.text}", flush=True)
            if model is None:
                model = get_model()
            torch.manual_seed(ls); random.seed(ls); np.random.seed(ls)
            wav = model.generate(s.text, exaggeration=m["exaggeration"], cfg_weight=m["cfg"],
                                 temperature=m["temperature"]).cpu()
            sr = model.sr
            cache.save(key, wav, sr)
        wavs[id(s)] = wav
    if hits:
        log(f"{hits}/{total} lines reused from cache")
    if sr is None:
        raise ValueError("nothing to say")

    gap = torch.zeros(1, int(GAP * sr))
    pieces = []
    for s in segs:
        if isinstance(s, Pause):
            pieces.append(torch.zeros(1, int(s.seconds * sr)))
        else:
            pieces += [wavs[id(s)], gap]
    return torch.cat(pieces, dim=1), sr


def main():
    ap = argparse.ArgumentParser(
        prog="chatterbox-narrate",
        description="Turn a mood-tagged script into one narrated audio file with Chatterbox TTS.",
        epilog="Moods: " + ", ".join(MOODS) + ". Tags: [mood], [pause N], [exaggeration=X cfg=Y temperature=Z].")
    ap.add_argument("script"); ap.add_argument("out")
    ap.add_argument("--voice", help="reference clip to clone (about 10 s, clean speech)")
    ap.add_argument("--seed", type=int, default=42, help="same seed = same result")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help=f"where rendered lines are kept (default {default_dir()})")
    ap.add_argument("--no-cache", action="store_true", help="render every line again and keep nothing")
    a = ap.parse_args()

    # Check the whole script before loading a multi-GB model.
    try:
        segs = parse(a.script)
    except ScriptError as e:
        sys.exit(f"{a.script}: {e}")
    except OSError as e:
        sys.exit(f"can't read script: {e}")
    if not any(isinstance(s, Say) for s in segs):
        sys.exit(f"{a.script}: nothing to say")

    import torch
    import torchaudio as ta

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")

    def load_model():
        from chatterbox.tts import ChatterboxTTS

        print(f"loading Chatterbox on {device}...", flush=True)
        model = ChatterboxTTS.from_pretrained(device=device)
        if a.voice:
            model.prepare_conditionals(a.voice)
        return model

    cache = LineCache(None if a.no_cache else (a.cache_dir or default_dir()))
    try:
        voice_digest = file_digest(a.voice)
    except OSError as e:
        sys.exit(f"can't read voice clip: {e}")
    audio, sr = render(segs, load_model, seed=a.seed, voice_digest=voice_digest,
                       device=device, cache=cache, engine=engine_version())
    ta.save(a.out, audio, sr)
    print("saved", a.out)


if __name__ == "__main__":
    main()
