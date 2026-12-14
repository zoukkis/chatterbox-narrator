# chatterbox-narrator

**Write a voiceover script, tag each line with a mood (`[calm]`, `[dramatic]`, `[pause 1]`), and get one narrated audio file.** Free, open source and runs locally, built on [Chatterbox TTS](https://github.com/resemble-ai/chatterbox) by Resemble AI. It also includes a tool that makes a clean voice-cloning clip from any video, with background music removed by [Demucs](https://github.com/adefossez/demucs).

```text
[calm] The town was quiet that night.
[serious] No one noticed the lights in the old factory.
[pause 1]
[dramatic] But something was waking up.
[intense] And it was coming for them.
```

```bash
chatterbox-narrate examples/mystery.txt narration.wav --voice my_voice.wav
```

## Why this exists

Chatterbox is one of the most expressive open-source text-to-speech models, but each generation uses **one** emotion setting (`exaggeration`) for the whole text. Real voiceovers need calm setup lines *and* dramatic payoffs. chatterbox-narrator splits your script into lines, generates each one with its own emotion and pacing, and stitches them together with the pauses you ask for, all in the same cloned voice.

Good for YouTube and TikTok voiceovers, trailers, documentary-style narration, audiobooks, games and podcasts.

## Features

- **Per-line emotion control** with simple tags: `[calm]` `[normal]` `[serious]` `[dramatic]` `[intense]`
- **Exact pauses**: `[pause 1.5]`; a blank line adds a short pause
- **Custom settings per line**: `[exaggeration=0.9 cfg=0.2 temperature=0.7]`
- **Zero-shot voice cloning** from a ~10 second reference clip (`--voice`)
- **Reproducible takes**: same `--seed` gives the same result; change it for a different take
- **Voice clip maker** (`chatterbox-voice-clip`): cut ~10 s from any video or audio, **remove background music**, normalize it and save the clip Chatterbox expects
- Runs on an NVIDIA GPU (fast) or CPU (slower)

## Install

Requires Python 3.10–3.12 and [ffmpeg](https://ffmpeg.org/). An NVIDIA GPU with about 6 GB of VRAM is recommended.

```bash
# narrator only
pip install "git+https://github.com/zoukkis/chatterbox-narrator"

# narrator + voice clip maker (adds Demucs for music removal)
pip install "chatterbox-narrator[clip] @ git+https://github.com/zoukkis/chatterbox-narrator"
```

Using [uv](https://docs.astral.sh/uv/) in a fresh environment is recommended, because Chatterbox pins specific PyTorch versions:

```bash
uv venv --python 3.11 && uv pip install "chatterbox-narrator[clip] @ git+https://github.com/zoukkis/chatterbox-narrator"
```

The Chatterbox model weights (a few GB) download automatically on first run.

## Usage

### 1. Narrate a script

```bash
chatterbox-narrate script.txt out.wav                       # built-in default voice
chatterbox-narrate script.txt out.wav --voice ref.wav       # clone a voice
chatterbox-narrate script.txt out.wav --voice ref.wav --seed 7   # different take
chatterbox-narrate script.txt out.wav --device cpu          # no GPU
```

**Re-runs only render what changed.** Every finished line is cached (in `~/.cache/chatterbox-narrator`, or `--cache-dir`). Fix one word, add a line or retune one mood and run again: only those lines are generated, and the rest are reused. If a long render crashes or you stop it, the next run carries on where it left off. When every line is cached the model is not loaded at all, so a re-run takes about two seconds. Use `--no-cache` to always render everything.

Each line's seed comes from `--seed` and the line's text, not its position, so inserting a line doesn't change the takes of the lines around it.

### 2. Make a voice clip from a video (music removed)

```bash
chatterbox-voice-clip interview.mp4 --start 1:23 --duration 10 -o ref.wav
chatterbox-voice-clip podcast.mp3 --start 300 -o ref.wav --keep-music   # already clean speech
```

To get audio from YouTube, TikTok and other sites, download it first with [yt-dlp](https://github.com/yt-dlp/yt-dlp): `yt-dlp -x --audio-format wav <url>`.

## Script format

| Tag | Effect |
|---|---|
| `[calm]` | low emotion, steady |
| `[normal]` | Chatterbox defaults |
| `[serious]` | restrained, slightly slower |
| `[dramatic]` | expressive, slower, weightier |
| `[intense]` | maximum emotion |
| `[pause 1.5]` | 1.5 seconds of silence (can be on its own line or before text) |
| `[exaggeration=0.9 cfg=0.2]` | custom values for this line onward |
| *(no tag)* | keeps the previous line's mood |
| *(blank line)* | short pause |
| `# ...` | comment, not spoken |

Preset values (`exaggeration` / `cfg_weight` / `temperature`):

| Mood | exaggeration | cfg | temperature |
|---|---|---|---|
| calm | 0.30 | 0.55 | 0.7 |
| normal | 0.50 | 0.50 | 0.8 |
| serious | 0.45 | 0.40 | 0.7 |
| dramatic | 0.80 | 0.30 | 0.8 |
| intense | 1.05 | 0.25 | 0.8 |

Edit `MOODS` in `chatterbox_narrator/script.py` to change them or add your own.

The whole script is checked before the model loads, so a typo on the last line is reported at once, with its line number, instead of after minutes of rendering. Settings are range-checked (`cfg` 0–1, `exaggeration` 0–2, pauses up to 30 s).

More examples are in [`examples/`](examples): `mystery.txt`, `documentary.txt` and `trailer.txt`.

## FAQ

**How do I make Chatterbox TTS sound more dramatic or emotional?**
Raise `exaggeration` (0.7–1.0) and lower `cfg_weight` (about 0.3). Higher exaggeration tends to speed speech up, and a lower cfg slows it back down. With this tool, just tag the line `[dramatic]` or `[intense]`. Punctuation helps too: "It's here… and it's awake." sounds more dramatic than the same words without the pause.

**Can I use different emotions in different sentences with Chatterbox?**
Not in a single Chatterbox call; one generation uses one emotion setting. This tool does it by generating each line separately with its own settings and joining them, keeping the same voice throughout.

**How long should the voice cloning reference clip be?**
About 10 seconds of one person speaking clearly. Chatterbox only uses roughly the first 10 seconds. The clip's *style* carries over too: a calm reading gives calmer output, so for dramatic narration use a dramatic reference.

**How do I clone a voice from a video that has background music?**
Use `chatterbox-voice-clip video.mp4 --start <time> -o ref.wav`. It separates the voice from the music with Demucs before saving the clip. It works best when the voice is clearly louder than the music. Loud music, songs with vocals or heavy echo leave artifacts that the cloned voice will copy.

**Does it work without a GPU?**
Yes, with `--device cpu`. Four short lines take about 1.5 minutes on a modern desktop CPU, compared with seconds on a GPU.

**Is it free? Does it send my audio anywhere?**
Yes, it is free (MIT license), and everything runs locally. The only network use is the one-time model download from Hugging Face.

**Is the output watermarked?**
Yes. Chatterbox adds Resemble AI's inaudible Perth watermark to every generated clip.

## Development

```bash
pip install -e . pytest
pytest
```

The tests use a fake TTS model, so they run in seconds on CPU and never download the Chatterbox weights.

## Responsible use

Only clone voices you have permission to use, such as your own or voices licensed for this purpose (for example the [VCTK corpus](https://datashare.ed.ac.uk/handle/10283/3443), CC BY 4.0). Don't use this to impersonate real people or to deceive.

## Credits

- [Chatterbox TTS](https://github.com/resemble-ai/chatterbox) by Resemble AI (MIT) does the speech generation
- [Demucs](https://github.com/adefossez/demucs) by Meta AI Research (MIT) does the music and voice separation
- [ffmpeg](https://ffmpeg.org/) handles audio processing

## License

MIT, see [LICENSE](LICENSE).
