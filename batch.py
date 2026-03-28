"""Batch generate audiobook chapters from a directory of text files.

Usage:
  python batch.py /path/to/book/chapters/
  python batch.py /path/to/book/chapters/ --voice am_adam --speed 0.9
  python batch.py /path/to/book/chapters/ --output /path/to/output/

Each .txt file in the directory (and subdirectories) becomes a .wav file.
Files already generated are skipped automatically.
"""
import argparse
import os
import sys
import time
import numpy as np
import soundfile as sf
from pathlib import Path


SAMPLE_RATE = 24000
PAUSE_BETWEEN_SENTENCES = 0.35
PAUSE_BETWEEN_PARAGRAPHS = 0.5


def generate_chapter(pipe, txt_path, voice, speed):
    text = Path(txt_path).read_text(encoding="utf-8")
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    all_audio = []
    for i, para in enumerate(paragraphs):
        sys.stdout.write(f"\r    Paragraph {i+1}/{len(paragraphs)}...")
        sys.stdout.flush()
        for _, _, audio in pipe(para, voice=voice, speed=speed):
            arr = audio.numpy() if hasattr(audio, "numpy") else np.array(audio)
            all_audio.append(arr)
            all_audio.append(np.zeros(int(SAMPLE_RATE * PAUSE_BETWEEN_SENTENCES), dtype=np.float32))
        all_audio.append(np.zeros(int(SAMPLE_RATE * PAUSE_BETWEEN_PARAGRAPHS), dtype=np.float32))

    print()
    return np.concatenate(all_audio) if all_audio else np.array([], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(
        description="Batch generate audiobook chapters from a directory of .txt files"
    )
    parser.add_argument("input_dir", help="Directory containing .txt files")
    parser.add_argument("--voice", default="af_heart", help="Voice ID (default: af_heart)")
    parser.add_argument("--speed", type=float, default=0.95, help="Narration speed (default: 0.95)")
    parser.add_argument("--output", default=None,
                        help="Output directory (default: wav files next to txt files)")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        print(f"Error: {input_dir} is not a directory")
        sys.exit(1)

    # Collect all .txt files recursively, sorted
    txt_files = sorted(input_dir.rglob("*.txt"))
    if not txt_files:
        print(f"No .txt files found in {input_dir}")
        sys.exit(1)

    lang_code = "a" if args.voice.startswith("a") else "b"

    print("=" * 55)
    print(f"  Batch Audiobook Generation")
    print(f"  Voice: {args.voice}  |  Speed: {args.speed}")
    print(f"  Chapters: {len(txt_files)}")
    print(f"  Source: {input_dir}")
    print("=" * 55)

    from kokoro import KPipeline
    print("\nLoading Kokoro TTS model...")
    pipe = KPipeline(lang_code=lang_code)

    total_start = time.time()
    total_duration = 0
    completed = 0

    for txt_path in txt_files:
        name = txt_path.stem

        if args.output:
            # Preserve subdirectory structure in output
            rel = txt_path.relative_to(input_dir)
            out_wav = Path(args.output) / rel.with_suffix(".wav")
            out_wav.parent.mkdir(parents=True, exist_ok=True)
        else:
            out_wav = txt_path.with_suffix(".wav")

        if out_wav.exists():
            print(f"\n  [{completed+1}/{len(txt_files)}] SKIP (exists): {name}")
            completed += 1
            continue

        print(f"\n  [{completed+1}/{len(txt_files)}] {name}")
        ch_start = time.time()

        audio = generate_chapter(pipe, txt_path, args.voice, args.speed)
        if len(audio) == 0:
            completed += 1
            continue

        duration = len(audio) / SAMPLE_RATE
        total_duration += duration

        sf.write(str(out_wav), audio, SAMPLE_RATE)
        elapsed = time.time() - ch_start
        completed += 1

        print(f"    Duration: {duration/60:.1f} min | Time: {elapsed:.0f}s | RTF: {elapsed/duration:.2f}x")
        print(f"    Saved: {out_wav}")

    total_elapsed = time.time() - total_start

    print(f"\n{'=' * 55}")
    print(f"  ALL DONE!")
    if total_duration > 0:
        print(f"  Total audio:    {total_duration/60:.1f} minutes ({total_duration/3600:.1f} hours)")
        print(f"  Total time:     {total_elapsed/60:.1f} minutes")
        print(f"  Avg RTF:        {total_elapsed/total_duration:.2f}x")
    print(f"{'=' * 55}")


if __name__ == "__main__":
    main()
