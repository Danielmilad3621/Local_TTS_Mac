"""Batch generate all Atomic Habits chapters."""
import os, sys, time
import numpy as np
import soundfile as sf
from pathlib import Path
from kokoro import KPipeline

SAMPLE_RATE = 24000
VOICE = "af_heart"
SPEED = 0.95

FILES = [
    "/Users/danie/Desktop/Atomic Habits/Part 1 - The Fundamentals/01 - The Surprising Power of Atomic Habits.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 1 - The Fundamentals/02 - How Your Habits Shape Your Identity.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 1 - The Fundamentals/03 - How to Build Better Habits in 4 Simple Steps.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 2 - The 1st Law (Make It Obvious)/04 - The Man Who Didn't Look Right.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 2 - The 1st Law (Make It Obvious)/05 - The Best Way to Start a New Habit.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 2 - The 1st Law (Make It Obvious)/06 - Motivation Is Overrated.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 2 - The 1st Law (Make It Obvious)/07 - The Secret to Self-Control.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 3 - The 2nd Law (Make It Attractive)/08 - How to Make a Habit Irresistible.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 3 - The 2nd Law (Make It Attractive)/09 - The Role of Family and Friends in Shaping Your Habits.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 3 - The 2nd Law (Make It Attractive)/10 - How to Find and Fix the Causes of Your Bad Habits.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 4 - The 3rd Law (Make It Easy)/11 - Walk Slowly but Never Backward.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 4 - The 3rd Law (Make It Easy)/12 - The Law of Least Effort.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 4 - The 3rd Law (Make It Easy)/13 - How to Stop Procrastinating by Using the Two-Minute Rule.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 4 - The 3rd Law (Make It Easy)/14 - How to Make Good Habits Inevitable and Bad Habits Impossible.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 5 - The 4th Law (Make It Satisfying)/15 - The Cardinal Rule of Behavior Change.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 5 - The 4th Law (Make It Satisfying)/16 - How to Stick with Good Habits Every Day.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 5 - The 4th Law (Make It Satisfying)/17 - How an Accountability Partner Can Change Everything.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 6 - Advanced Tactics/18 - The Truth About Talent.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 6 - Advanced Tactics/19 - The Goldilocks Rule.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 6 - Advanced Tactics/20 - The Downside of Creating Good Habits.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 7 - Closing/21 - Conclusion.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 7 - Closing/22 - Appendix.txt",
    "/Users/danie/Desktop/Atomic Habits/Part 7 - Closing/23 - Acknowledgments.txt",
]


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
    print("=" * 55)
    print("  Atomic Habits — Full Audiobook Generation")
    print(f"  Voice: {VOICE}  |  Speed: {SPEED}")
    print(f"  Chapters: {len(FILES)}")
    print("=" * 55)

    print("\nLoading Kokoro TTS model...")
    pipe = KPipeline(lang_code="a")

    total_start = time.time()
    total_duration = 0
    completed = 0

    for txt_path in FILES:
        name = Path(txt_path).stem
        out_wav = txt_path.replace(".txt", ".wav")

        # Skip if already generated
        if os.path.exists(out_wav):
            print(f"\n  [{completed+1}/{len(FILES)}] SKIP (exists): {name}")
            completed += 1
            continue

        print(f"\n  [{completed+1}/{len(FILES)}] {name}")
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
