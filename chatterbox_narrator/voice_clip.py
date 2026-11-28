"""Cut a clean voice reference clip out of any video or audio, with background music removed.

Usage:
  chatterbox-voice-clip input.mp4 --start 1:23 --duration 10 -o narrator.wav

Steps: ffmpeg cuts the section -> Demucs separates the voice from music -> ffmpeg trims
leading silence, normalizes loudness and saves 24 kHz mono WAV (what Chatterbox expects).
Needs ffmpeg on PATH and the [clip] extra: pip install "chatterbox-narrator[clip]"
"""
import argparse, glob, os, shutil, subprocess, sys, tempfile


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd[:3])} ...\n{r.stderr[-2000:]}")


def main():
    ap = argparse.ArgumentParser(
        prog="chatterbox-voice-clip",
        description="Make a clean voice-cloning reference clip from a video/audio file, removing background music.")
    ap.add_argument("input", help="video or audio file (anything ffmpeg reads)")
    ap.add_argument("--start", default="0", help="start time, e.g. 83 or 1:23 (default 0)")
    ap.add_argument("--duration", default="10", help="seconds to keep (default 10; Chatterbox uses ~10 s)")
    ap.add_argument("-o", "--output", required=True, help="output .wav")
    ap.add_argument("--keep-music", action="store_true", help="skip music removal (voice is already clean)")
    ap.add_argument("--device", default=None, help="cuda or cpu for Demucs (default: try cuda, fall back to cpu)")
    a = ap.parse_args()

    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found. Install it first (e.g. sudo apt install ffmpeg / brew install ffmpeg).")

    with tempfile.TemporaryDirectory() as t:
        cut = os.path.join(t, "cut.wav")
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", str(a.start), "-t", str(a.duration),
             "-i", a.input, "-vn", "-ac", "2", "-ar", "44100", cut])
        voice = cut
        if not a.keep_music:
            print("separating voice from music with Demucs...", flush=True)
            base = [sys.executable, "-m", "demucs", "--two-stems=vocals", "-o", os.path.join(t, "sep")]
            devices = [a.device] if a.device else ["cuda", "cpu"]
            for i, dev in enumerate(devices):
                try:
                    run(base + ["-d", dev, cut]); break
                except RuntimeError as e:
                    if i == len(devices) - 1:
                        sys.exit(f"Demucs failed. Is the [clip] extra installed?\n{e}")
            voice = glob.glob(os.path.join(t, "sep", "*", "cut", "vocals.wav"))[0]
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", voice, "-af",
             "silenceremove=start_periods=1:start_threshold=-45dB,loudnorm=I=-18:TP=-2",
             "-ac", "1", "-ar", "24000", a.output])
    print("saved", a.output)


if __name__ == "__main__":
    main()
