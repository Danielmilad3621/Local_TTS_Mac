# Local TTS for Mac

Run text-to-speech locally on your Mac. No API keys, no cloud — everything runs on-device.

## Engines

- **Kokoro TTS** — fast, high-quality English voices (24 voices). Used by `tts_generate.py` and `batch.py`.
- **Coqui TTS** — multilingual, supports voice cloning via XTTS v2. Used by `test_tts.py` and `test_xtts.py`.

## Quick Start

```bash
git clone https://github.com/Danielmilad3621/Local_TTS_Mac.git
cd Local_TTS_Mac
chmod +x setup.sh
./setup.sh
source venv/bin/activate
```

> **Note:** The setup script creates a fresh `venv/` and installs everything from `requirements.txt`. The `venv/` and `output/` folders are not tracked in git, so each machine builds its own.

## Usage

### Generate audio from a text file

```bash
python tts_generate.py input.txt
python tts_generate.py input.txt --voice am_adam --speed 0.9
python tts_generate.py input.txt --format mp3
python tts_generate.py --list-voices
```

### Batch process a folder of text files

```bash
python batch.py /path/to/text-files/
python batch.py /path/to/text-files/ --voice bf_emma --output ./audio-output/
```

### Test scripts

```bash
python test_tts.py          # Quick Coqui TTS test
python test_xtts.py         # XTTS v2 test (voice cloning capable)
```

### MCP server (for Claude Code / Claude Desktop)

`mcp_server.py` exposes the TTS engine as MCP tools so Claude can generate audio directly. It provides three tools: `list_voices`, `tts_from_text`, and `tts_from_file`.

Run it from the project directory:

```bash
source venv/bin/activate
python mcp_server.py
```

To register it with Claude Desktop, add this to your `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "tts": {
      "command": "/absolute/path/to/Local_TTS_Mac/venv/bin/python",
      "args": ["/absolute/path/to/Local_TTS_Mac/mcp_server.py"]
    }
  }
}
```

## Voices

| Prefix | Style |
|--------|-------|
| `af_`  | American Female |
| `am_`  | American Male |
| `bf_`  | British Female |
| `bm_`  | British Male |

Popular picks: `af_heart`, `bf_emma`, `am_adam`, `bm_george`

## Requirements

- macOS (Apple Silicon or Intel)
- Python 3.11+
- ffmpeg (optional, for MP3 output): `brew install ffmpeg`

## Project Structure

```
tts_core.py             # Pure library — text-splitting + audio generation (no I/O side effects)
tts_generate.py         # CLI wrapper — text file to audio
batch.py                # Batch process a folder of .txt files
mcp_server.py           # MCP server — exposes TTS as tools for Claude Code/Desktop
batch_48_laws.py        # Reference script (hardcoded paths, edit before use)
batch_atomic_habits.py  # Reference script (hardcoded paths, edit before use)
test_tts.py             # Quick Coqui TTS test
test_xtts.py            # XTTS v2 voice cloning test
sample.txt              # Sample input for testing
setup.sh                # One-command setup for new machines
requirements.txt        # Python dependencies (kokoro, TTS, torch, mcp, ...)
```
