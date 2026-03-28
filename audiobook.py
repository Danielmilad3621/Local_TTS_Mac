"""
Audiobook Producer — Convert text files to audiobook-quality audio using Kokoro TTS.

Usage:
  python audiobook.py input.txt                          # Use default voice
  python audiobook.py input.txt --voice af_heart         # Pick a voice
  python audiobook.py input.txt --voice bf_emma --speed 0.9  # Slower narration
  python audiobook.py input.txt --list-voices            # Show all voices
  python audiobook.py input.txt --output my_audiobook    # Custom output folder name

Voices (prefix = style):
  af_ = American Female    am_ = American Male
  bf_ = British Female     bm_ = British Male

Popular voices for audiobooks:
  af_heart, af_nova, af_sky, bf_emma, bf_isabella,
  am_adam, am_michael, bm_daniel, bm_george
"""

import argparse
import os
import sys
import time
import numpy as np
import soundfile as sf
from pathlib import Path


SAMPLE_RATE = 24000
PAUSE_BETWEEN_SENTENCES = 0.35   # seconds of silence between segments
PAUSE_BETWEEN_PARAGRAPHS = 0.8   # seconds of silence between paragraphs
PAUSE_BETWEEN_CHAPTERS = 2.0     # seconds of silence between chapters


def make_silence(duration_sec):
    return np.zeros(int(SAMPLE_RATE * duration_sec), dtype=np.float32)


def split_into_chapters(text):
    """Split text by chapter markers (Chapter X, CHAPTER X, or --- separators)."""
    import re
    # Split on common chapter patterns
    parts = re.split(r'\n(?=(?:Chapter|CHAPTER)\s+\d+|(?:Chapter|CHAPTER)\s+[IVXLC]+|---+)', text)
    chapters = []
    for part in parts:
        stripped = part.strip()
        if stripped:
            chapters.append(stripped)
    return chapters if len(chapters) > 1 else [text]


def split_into_paragraphs(text):
    """Split text into paragraphs by double newlines."""
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    return paragraphs


def list_voices():
    from kokoro import KPipeline
    print("Loading Kokoro to discover voices...\n")

    voices_info = {
        "af_heart": "American Female - Heart (warm, expressive)",
        "af_alloy": "American Female - Alloy",
        "af_aoede": "American Female - Aoede",
        "af_bella": "American Female - Bella",
        "af_jessica": "American Female - Jessica",
        "af_kore": "American Female - Kore",
        "af_nicole": "American Female - Nicole",
        "af_nova": "American Female - Nova",
        "af_river": "American Female - River",
        "af_sarah": "American Female - Sarah",
        "af_sky": "American Female - Sky",
        "am_adam": "American Male - Adam",
        "am_echo": "American Male - Echo",
        "am_eric": "American Male - Eric",
        "am_liam": "American Male - Liam",
        "am_michael": "American Male - Michael",
        "am_onyx": "American Male - Onyx",
        "bf_emma": "British Female - Emma",
        "bf_isabella": "British Female - Isabella",
        "bf_alice": "British Female - Alice",
        "bf_lily": "British Female - Lily",
        "bm_daniel": "British Male - Daniel",
        "bm_fable": "British Male - Fable",
        "bm_george": "British Male - George",
        "bm_lewis": "British Male - Lewis",
    }

    print("Available voices for audiobooks:\n")
    print(f"  {'Voice ID':<20} {'Description'}")
    print(f"  {'--------':<20} {'-----------'}")
    for vid, desc in voices_info.items():
        print(f"  {vid:<20} {desc}")

    print("\n  Tip: For audiobooks, try af_heart, bf_emma, am_adam, or bm_george")
    print("  Tip: Use --speed 0.9 for a slightly slower, more deliberate narration pace")


def produce_audiobook(input_file, voice, speed, output_dir, output_format):
    from kokoro import KPipeline

    text = Path(input_file).read_text(encoding="utf-8")
    book_name = Path(input_file).stem

    # Determine language from voice prefix
    lang_code = "a" if voice.startswith("a") else "b"

    print(f"  Book:   {input_file}")
    print(f"  Voice:  {voice}")
    print(f"  Speed:  {speed}")
    print(f"  Lang:   {'American English' if lang_code == 'a' else 'British English'}")
    print(f"  Output: {output_dir}/")
    print()

    # Initialize pipeline
    print("Loading Kokoro TTS model...")
    pipe = KPipeline(lang_code=lang_code)

    # Split into chapters
    chapters = split_into_chapters(text)
    total_chapters = len(chapters)
    print(f"Found {total_chapters} chapter(s)\n")

    os.makedirs(output_dir, exist_ok=True)

    all_chapter_files = []
    total_duration = 0

    for ch_idx, chapter_text in enumerate(chapters):
        ch_num = ch_idx + 1
        print(f"--- Chapter {ch_num}/{total_chapters} ---")
        ch_start = time.time()

        paragraphs = split_into_paragraphs(chapter_text)
        audio_segments = []

        for p_idx, paragraph in enumerate(paragraphs):
            if not paragraph.strip():
                continue

            sys.stdout.write(f"\r  Paragraph {p_idx + 1}/{len(paragraphs)}...")
            sys.stdout.flush()

            # Generate audio for this paragraph
            para_segments = []
            for _, _, audio in pipe(paragraph, voice=voice, speed=speed):
                para_segments.append(audio.numpy() if hasattr(audio, 'numpy') else np.array(audio))
                para_segments.append(make_silence(PAUSE_BETWEEN_SENTENCES))

            if para_segments:
                # Remove last sentence pause, add paragraph pause instead
                para_segments[-1] = make_silence(PAUSE_BETWEEN_PARAGRAPHS)
                audio_segments.extend(para_segments)

        print()  # newline after progress

        if not audio_segments:
            print(f"  (empty chapter, skipping)")
            continue

        # Concatenate all audio for this chapter
        chapter_audio = np.concatenate(audio_segments)
        ch_duration = len(chapter_audio) / SAMPLE_RATE

        # Save chapter file
        if total_chapters == 1:
            ch_filename = f"{book_name}.wav"
        else:
            ch_filename = f"{book_name}_ch{ch_num:02d}.wav"

        ch_path = os.path.join(output_dir, ch_filename)
        sf.write(ch_path, chapter_audio, SAMPLE_RATE)

        ch_elapsed = time.time() - ch_start
        total_duration += ch_duration
        all_chapter_files.append(ch_path)

        print(f"  Saved: {ch_path}")
        print(f"  Duration: {ch_duration / 60:.1f} min | Generated in {ch_elapsed:.1f}s "
              f"(RTF: {ch_elapsed / ch_duration:.2f}x)\n")

    # Convert to MP3 if requested
    if output_format == "mp3":
        print("Converting to MP3...")
        mp3_files = []
        for wav_path in all_chapter_files:
            mp3_path = wav_path.replace(".wav", ".mp3")
            os.system(f'ffmpeg -y -i "{wav_path}" -codec:a libmp3lame -qscale:a 2 "{mp3_path}" 2>/dev/null')
            if os.path.exists(mp3_path):
                mp3_files.append(mp3_path)
                os.remove(wav_path)
                print(f"  {mp3_path}")
        all_chapter_files = mp3_files

    # Create a combined full-book file if multiple chapters
    if total_chapters > 1 and all_chapter_files:
        print("\nMerging into full audiobook...")
        full_audio = []
        for ch_path in all_chapter_files:
            data, _ = sf.read(ch_path if ch_path.endswith('.wav') else ch_path)
            full_audio.append(data)
            full_audio.append(make_silence(PAUSE_BETWEEN_CHAPTERS))

        ext = ".mp3" if output_format == "mp3" else ".wav"
        full_path = os.path.join(output_dir, f"{book_name}_full.wav")
        sf.write(full_path, np.concatenate(full_audio), SAMPLE_RATE)

        if output_format == "mp3":
            mp3_full = full_path.replace(".wav", ".mp3")
            os.system(f'ffmpeg -y -i "{full_path}" -codec:a libmp3lame -qscale:a 2 "{mp3_full}" 2>/dev/null')
            if os.path.exists(mp3_full):
                os.remove(full_path)
                full_path = mp3_full

        print(f"  Full book: {full_path}")

    # Summary
    print(f"\n{'='*50}")
    print(f"  DONE!")
    print(f"  Total audio: {total_duration / 60:.1f} minutes")
    print(f"  Files in:    {output_dir}/")
    print(f"{'='*50}")
    print(f"\n  Play with:  afplay {all_chapter_files[0]}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert text files to audiobook audio using Kokoro TTS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument("input", nargs="?", help="Path to input text file (.txt)")
    parser.add_argument("--voice", default="af_heart",
                        help="Voice ID (default: af_heart). Use --list-voices to see all")
    parser.add_argument("--speed", type=float, default=0.95,
                        help="Narration speed (default: 0.95, range: 0.5-2.0)")
    parser.add_argument("--output", default=None,
                        help="Output directory name (default: audiobook_<bookname>)")
    parser.add_argument("--format", choices=["wav", "mp3"], default="wav",
                        help="Output format (default: wav)")
    parser.add_argument("--list-voices", action="store_true",
                        help="Show all available voices and exit")

    args = parser.parse_args()

    if args.list_voices:
        list_voices()
        return

    if not args.input:
        parser.print_help()
        return

    if not os.path.exists(args.input):
        print(f"Error: File not found: {args.input}")
        sys.exit(1)

    output_dir = args.output or f"audiobook_{Path(args.input).stem}"
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", output_dir)

    print(f"\n  Audiobook Producer (Kokoro TTS)\n{'='*40}")
    produce_audiobook(args.input, args.voice, args.speed, output_dir, args.format)


if __name__ == "__main__":
    main()
