"""Batch generate all 48 Laws of Power chapters."""
import os, sys, time
import numpy as np
import soundfile as sf
from pathlib import Path
from kokoro import KPipeline

SAMPLE_RATE = 24000
VOICE = "af_heart"
SPEED = 0.95

DIRS = [
    "/Users/danie/Desktop/The 48 Laws of Power/Part 0 - Preface",
    "/Users/danie/Desktop/The 48 Laws of Power/Part 1 - Laws 1-8",
    "/Users/danie/Desktop/The 48 Laws of Power/Part 2 - Laws 9-16",
    "/Users/danie/Desktop/The 48 Laws of Power/Part 3 - Laws 17-24",
    "/Users/danie/Desktop/The 48 Laws of Power/Part 4 - Laws 25-32",
    "/Users/danie/Desktop/The 48 Laws of Power/Part 5 - Laws 33-40",
    "/Users/danie/Desktop/The 48 Laws of Power/Part 6 - Laws 41-48",
]


def get_all_txt_files():
    files = []
    for d in DIRS:
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.endswith(".txt"):
                    files.append(os.path.join(d, f))
    return files


def generate_chapter(pipe, txt_path):
    text = Path(txt_path).read_text(encoding="utf-8")
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    all_audio = []
    for i, para in enumerate(paragraphs):
        sys.stdout.write(f"\r    Paragraph {i+1}/{len(paragraphs)}...")
        sys.stdout.flush()
        for _, _, audio in pipe(para, voice=VOICE, speed=SPEED):
            arr = audio.numpy() if hasattr(audio, "numpy") else np.array(audio)
            all_audio.append(arr)
            all_audio.append(np.zeros(int(SAMPLE_RATE * 0.35), dtype=np.float32))
        all_audio.append(np.zeros(int(SAMPLE_RATE * 0.5), dtype=np.float32))

    print()
    return np.concatenate(all_audio)


def main():
    files = get_all_txt_files()

    print("=" * 55)
    print("  The 48 Laws of Power — Full Audiobook Generation")
    print(f"  Voice: {VOICE}  |  Speed: {SPEED}")
    print(f"  Chapters: {len(files)}")
    print("=" * 55)

    print("\nLoading Kokoro TTS model...")
    pipe = KPipeline(lang_code="a")

    total_start = time.time()
    total_duration = 0
    completed = 0

    for txt_path in files:
        name = Path(txt_path).stem
        out_wav = txt_path.replace(".txt", ".wav")

        if os.path.exists(out_wav):
            print(f"\n  [{completed+1}/{len(files)}] SKIP (exists): {name}")
            completed += 1
            continue

        print(f"\n  [{completed+1}/{len(files)}] {name}")
        ch_start = time.time()

        audio = generate_chapter(pipe, txt_path)
        duration = len(audio) / SAMPLE_RATE
        total_duration += duration

        sf.write(out_wav, audio, SAMPLE_RATE)
        elapsed = time.time() - ch_start
        completed += 1

        print(f"    Duration: {duration/60:.1f} min | Time: {elapsed:.0f}s | RTF: {elapsed/duration:.2f}x")
        print(f"    Saved: {out_wav}")

    total_elapsed = time.time() - total_start

    print(f"\n{'=' * 55}")
    print(f"  ALL DONE!")
    print(f"  Total audio:    {total_duration/60:.1f} minutes ({total_duration/3600:.1f} hours)")
    print(f"  Total time:     {total_elapsed/60:.1f} minutes")
    print(f"  Avg RTF:        {total_elapsed/total_duration:.2f}x")
    print(f"{'=' * 55}")


if __name__ == "__main__":
    main()
