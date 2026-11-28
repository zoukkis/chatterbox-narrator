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
"""
import argparse, random, re, sys
import numpy as np
import torch
import torchaudio as ta
from chatterbox.tts import ChatterboxTTS

MOODS = {
    #            exaggeration, cfg (lower = slower, weightier), temperature
    "calm":     (0.30, 0.55, 0.7),
    "normal":   (0.50, 0.50, 0.8),
    "serious":  (0.45, 0.40, 0.7),
    "dramatic": (0.80, 0.30, 0.8),
    "intense":  (1.05, 0.25, 0.8),
}
GAP = 0.35          # silence between segments (seconds)
BLANK_PAUSE = 0.6   # silence for a blank line

def parse(path):
    segs, mood = [], dict(zip(("exaggeration", "cfg", "temperature"), MOODS["normal"]))
    for n, raw in enumerate(open(path, encoding="utf-8"), 1):
        line = raw.strip()
        if line.startswith("#"):
            continue
        if not line:
            segs.append(("pause", BLANK_PAUSE)); continue
        m = re.match(r"^\[([^\]]+)\]\s*(.*)$", line)
        text = line
        if m:
            tag, text = m.group(1).strip().lower(), m.group(2).strip()
            if tag.startswith("pause"):
                parts = tag.split()
                segs.append(("pause", float(parts[1]) if len(parts) > 1 else 1.0))
                if not text: continue
            elif tag in MOODS:
                mood = dict(zip(("exaggeration", "cfg", "temperature"), MOODS[tag]))
            else:
                mood = dict(mood)
                for k, v in re.findall(r"(\w+)\s*=\s*([\d.]+)", tag):
                    if k not in mood:
                        sys.exit(f"line {n}: unknown setting '{k}' (use exaggeration, cfg, temperature)")
                    mood[k] = float(v)
                if not re.findall(r"(\w+)\s*=", tag):
                    sys.exit(f"line {n}: unknown tag [{tag}]. Moods: {', '.join(MOODS)}, or [pause N]")
        if text:
            segs.append(("say", text, dict(mood)))
    return segs

def main():
    ap = argparse.ArgumentParser(
        prog="chatterbox-narrate",
        description="Turn a mood-tagged script into one narrated audio file with Chatterbox TTS.",
        epilog="Moods: " + ", ".join(MOODS) + ". Tags: [mood], [pause N], [exaggeration=X cfg=Y temperature=Z].")
    ap.add_argument("script"); ap.add_argument("out")
    ap.add_argument("--voice", help="reference clip to clone (about 10 s, clean speech)")
    ap.add_argument("--seed", type=int, default=42, help="same seed = same result")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    segs = parse(a.script)
    model = ChatterboxTTS.from_pretrained(device=a.device)
    if a.voice:
        model.prepare_conditionals(a.voice)
    sr, gap, pieces = model.sr, torch.zeros(1, int(GAP * model.sr)), []
    total = sum(s[0] == "say" for s in segs)
    i = 0
    for s in segs:
        if s[0] == "pause":
            pieces.append(torch.zeros(1, int(s[1] * sr))); continue
        i += 1
        text, m = s[1], s[2]
        print(f"[{i}/{total}] exag={m['exaggeration']:.2f} cfg={m['cfg']:.2f}  {text}", flush=True)
        seed = a.seed + i
        torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
        wav = model.generate(text, exaggeration=m["exaggeration"], cfg_weight=m["cfg"],
                             temperature=m["temperature"]).cpu()
        pieces += [wav, gap]
    ta.save(a.out, torch.cat(pieces, dim=1), sr)
    print("saved", a.out)

if __name__ == "__main__":
    main()
