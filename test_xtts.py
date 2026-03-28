"""XTTS v2 test — high-quality multilingual TTS with voice cloning.

Usage:
  python test_xtts.py                          # use default voice
  python test_xtts.py --speaker my_voice.wav   # clone a voice from a WAV file
"""
import argparse
import os
from TTS.api import TTS

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--text", default="Hey there! This is the XTTS version 2 model running entirely on your MacBook. Pretty cool, right?")
parser.add_argument("--speaker", help="Path to a reference WAV file for voice cloning")
parser.add_argument("--language", default="en")
args = parser.parse_args()

print("Loading XTTS v2 model (first run downloads ~1.8 GB)...")
tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2")

out_path = os.path.join(OUTPUT_DIR, "test_xtts.wav")

if args.speaker:
    tts.tts_to_file(
        text=args.text,
        file_path=out_path,
        speaker_wav=args.speaker,
        language=args.language,
    )
else:
    tts.tts_to_file(
        text=args.text,
        file_path=out_path,
        speaker=tts.speakers[0] if tts.speakers else None,
        language=args.language,
    )

print(f"\nAudio saved to: {out_path}")
print("Play it with:  afplay output/test_xtts.wav")
