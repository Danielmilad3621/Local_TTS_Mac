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
tts_generate.py   # Main tool — text file to audio
batch.py          # Batch process a folder of .txt files
test_tts.py       # Quick Coqui TTS test
test_xtts.py      # XTTS v2 voice cloning test
sample.txt        # Sample input for testing
setup.sh          # One-command setup for new machines
requirements.txt  # Python dependencies
```
