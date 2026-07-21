"""One-off script: convert all Ego Is The Enemy txt files to audio in-place."""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from pathlib import Path
from tts_generate import generate_audio

VOICE = "bm_george"
SPEED = 0.95
FORMAT = "wav"

DIRS = [
    "/Users/daniel.salib/Desktop/Ego_Is_The_Enemy_Audiobook/00_Introduction",
    "/Users/daniel.salib/Desktop/Ego_Is_The_Enemy_Audiobook/04_Epilogue",
    "/Users/daniel.salib/Desktop/Ego_Is_The_Enemy_Audiobook/Part_I_Aspire",
    "/Users/daniel.salib/Desktop/Ego_Is_The_Enemy_Audiobook/Part_II_Success",
    "/Users/daniel.salib/Desktop/Ego_Is_The_Enemy_Audiobook/Part_III_Failure",
]

txt_files = []
for d in DIRS:
    txt_files.extend(sorted(Path(d).glob("*.txt")))

print(f"Found {len(txt_files)} files to process\n")

for i, txt_path in enumerate(txt_files, 1):
    out_wav = txt_path.with_suffix(".wav")
    if out_wav.exists():
        print(f"[{i}/{len(txt_files)}] SKIP (already exists): {out_wav.name}\n")
        continue

    print(f"[{i}/{len(txt_files)}] {txt_path.name}")
    print("=" * 60)
    generate_audio(
        input_file=str(txt_path),
        voice=VOICE,
        speed=SPEED,
        output_dir=str(txt_path.parent),
        output_format=FORMAT,
    )
    print()

print("All done!")
