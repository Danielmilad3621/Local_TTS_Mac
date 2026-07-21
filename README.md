# Local TTS for Mac

Run text-to-speech locally on your Mac. No API keys, no cloud — everything runs on-device.

## Engines / backends

The CLI synthesizes via a pluggable **backend** (auto-selected):

| Backend | What it is | Notes |
|---------|------------|-------|
| `mlx`   | MLX-Audio Kokoro-82M (bf16) | Fastest on Apple Silicon (~20× real-time). Falls back to torch per-chunk on the known mlx-audio vocoder bug, so output is always correct. |
| `torch` | PyTorch `kokoro` KPipeline | Reliable reference/fallback (~14× real-time on M4 Max). Supports **weighted voice blends**. |
| `auto`  | MLX if available, else torch | Default. |
| `chatterbox` | Chatterbox Turbo (Resemble AI, MIT) via mlx-audio | **Most human-sounding.** Native 24 kHz, fully offline. Optional **voice cloning** from a ~10s reference WAV (`--ref-audio`). Best for natural narration. |
| `mlx-dia`, `mlx-csm` | Dia 1.6B / Sesame CSM-1B (experimental) | Dia = expressive **dialogue** (`[S1]/[S2]`, `(laughs)`); CSM = conversational. Not for long-form narration. |

Coqui TTS (`test_tts.py`, `test_xtts.py`) is kept only for the test scripts.

### Which voice should I use?

Kokoro's most natural voices (by the model's own quality grades + blind listening): **`af_heart`**
(grade A, warm — the default), **`af_bella`** (A-, most stable for long reads), **`bf_emma`**
(B-, best British). Male voices top out at C+ (`am_michael`/`am_fenrir`/`am_puck`); avoid `am_adam`.
For genuinely human narration beyond Kokoro's ceiling, use `--backend chatterbox`.
**Audition them all** with `python voice_lab.py` (see below).

## Quick Start

```bash
git clone https://github.com/Danielmilad3621/Local_TTS_Mac.git
cd Local_TTS_Mac
chmod +x setup.sh
./setup.sh
source venv/bin/activate
```

`setup.sh` builds a fresh `venv/` from `requirements.txt`. On Apple Silicon this includes the MLX fast path (`mlx`, `mlx-audio`); they're skipped automatically on other platforms.

## Usage

```bash
# Basic (auto backend, markdown-aware)
python tts_generate.py input.md

# Pick voice / speed / format
python tts_generate.py input.txt --voice am_adam --speed 0.9 --format mp3

# Fast MLX backend + loudness normalization (-16 LUFS / -1 dBTP)
python tts_generate.py input.md --backend mlx --normalize

# Most human-sounding: Chatterbox Turbo (downloads the model on first run)
python tts_generate.py input.md --backend chatterbox --normalize

# Chatterbox cloning your own narrator voice (record ~10s of clean mono speech)
python tts_generate.py input.md --backend chatterbox --ref-audio my_voice.wav

# Weighted voice blend (auto-routes to the torch backend)
python tts_generate.py input.txt --voice "af_heart:70,am_adam:30"

# List voices
python tts_generate.py --list-voices
```

Key flags: `--backend {auto,torch,mlx,mlx-dia,mlx-csm}`, `--model <hf-repo>`, `--normalize` (+ `--target-lufs`, `--true-peak`), `--no-clean-markdown`, `--max-chunk-chars N`. Env vars `TTS_BACKEND`, `TTS_MODEL`, `TTS_DEVICE`, `TTS_NORMALIZE`, `TTS_VOICE`, `TTS_SEED` are honored (CLI overrides env).

Features applied automatically: **markdown cleaning** (frontmatter, headings, links, code, blockquotes stripped; single newlines inside paragraphs collapsed), **sentence chunking** for long paragraphs, a live **progress bar** (rich), and a macOS **completion notification** (terminal-notifier/pync if installed, else `osascript`).

### Batch a folder

```bash
python batch.py /path/to/chapters/ --voice bf_emma --backend mlx --normalize --output ./audio/
```

Recurses `.txt`/`.md`, skips already-generated files, notifies per chapter (silent) and once at the end (with sound).

### Audition every voice — `voice_lab.py`

Pick the most human voice by ear. Generates the **same sample sentence with every voice** and
opens a clickable page with a player + rating per voice.

```bash
# All ~50 Kokoro-FastAPI voices (service must be running):
python voice_lab.py
# Local backends instead (incl. the bigger models):
python voice_lab.py --via mlx --backend mlx          # local Kokoro (MLX)
python voice_lab.py --via mlx --backend chatterbox    # Chatterbox

open output/voice_lab/index.html     # click through, star favourites, add notes
```

### Local API service (offline)

An always-on, OpenAI-compatible TTS endpoint for other projects on this Mac, via **Kokoro-FastAPI**
(run natively, loopback-only, no network exposure). Start it with `./start-service.sh`. See
`SERVICE.md` for full setup. Three ways to call it:

```bash
# 1. say.py — the one-command client (auto-plays):
python say.py "Hello from my Mac." --voice af_heart --play

# 2. Browser — zero code: http://127.0.0.1:8880/web   (docs: /docs)

# 3. curl:
curl -s http://127.0.0.1:8880/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"model":"kokoro","input":"Hi.","voice":"af_heart","response_format":"mp3"}' -o out.mp3
```

From Python in any other project (OpenAI SDK is drop-in compatible):

```python
from openai import OpenAI  # pip install openai
client = OpenAI(base_url="http://127.0.0.1:8880/v1", api_key="not-needed")
client.audio.speech.create(model="kokoro", voice="af_heart",
                           input="Hello.", response_format="mp3").stream_to_file("out.mp3")
```

### MCP server (Claude Code / Desktop)

`mcp_server.py` exposes `list_voices`, `tts_from_text`, `tts_from_file` (now with `backend`, `model`, `normalize` args). Register in `claude_desktop_config.json`:

```json
{ "mcpServers": { "tts": {
  "command": "/absolute/path/to/Local_TTS_Mac/venv/bin/python",
  "args": ["/absolute/path/to/Local_TTS_Mac/mcp_server.py"] } } }
```

## Voices

| Prefix | Style | | Prefix | Style |
|--------|-------|-|--------|-------|
| `af_`  | American Female | | `bf_` | British Female |
| `am_`  | American Male | | `bm_` | British Male |

Popular picks: `af_heart`, `bf_emma`, `am_adam`, `bm_george`. Blend with `"voice1:wt,voice2:wt"` (torch backend).

## Requirements

- macOS (Apple Silicon recommended for the MLX fast path)
- Python 3.11+
- ffmpeg (for MP3 + loudness normalization): `brew install ffmpeg`
- Optional: `brew install terminal-notifier` for clickable completion notifications

## Project Structure

```
tts_core.py             # Pure library — markdown clean, chunking, generation, normalization
backends/               # Pluggable backends (base, torch_kokoro, mlx_kokoro, chatterbox, mlx_extra)
tts_generate.py         # CLI — file -> audio (backend select, progress, notify)
batch.py                # Batch a folder of .txt/.md
voice_lab.py            # Audition every voice -> output/voice_lab/index.html compare page
say.py                  # One-command client for the local API ("how do I call it")
progress.py             # rich progress display (CLI only)
notify.py               # macOS completion notifications (CLI only)
mcp_server.py           # MCP server — TTS tools for Claude
SERVICE.md              # Local Kokoro-FastAPI API service setup (offline, launchd)
requirements.txt        # Dependencies (kokoro, mlx-audio[arm64], rich, torch, ...)
setup.sh                # One-command setup
```
