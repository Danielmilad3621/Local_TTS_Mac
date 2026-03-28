# TTS Audiobook Producer

Convert text files to audiobook-quality audio using local TTS models on macOS. No API keys, no cloud — everything runs on your Mac.

## Engines

- **Kokoro TTS** — fast, high-quality English voices (24 voices). Used by `audiobook.py` and `batch.py`.
- **Coqui TTS** — multilingual, supports voice cloning via XTTS v2. Used by `test_tts.py` and `test_xtts.py`.

## Quick Start

```bash
git clone https://github.com/Danielmilad3621/tts.git
cd tts
chmod +x setup.sh
./setup.sh
source venv/bin/activate
```

## Usage

### Single file → audiobook

```bash
python audiobook.py input.txt
python audiobook.py input.txt --voice am_adam --speed 0.9
python audiobook.py input.txt --format mp3
python audiobook.py --list-voices
```

### Batch process a folder of chapters

```bash
python batch.py /path/to/chapters/
python batch.py /path/to/chapters/ --voice bf_emma --output ./my_audiobook/
```

### Test scripts

```bash
python test_tts.py          # Quick Coqui TTS test
python test_xtts.py         # XTTS v2 test (voice cloning capable)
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
audiobook.py      # Main tool — single file to audiobook
batch.py          # Batch process a folder of .txt files
test_tts.py       # Quick Coqui TTS test
test_xtts.py      # XTTS v2 voice cloning test
sample_book.txt   # Sample input for testing
setup.sh          # One-command setup for new machines
requirements.txt  # Python dependencies
```
