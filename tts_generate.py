"""
Local TTS Generator — Convert text files to high-quality audio using Kokoro TTS.

Usage:
  python tts_generate.py input.txt                            # Use default voice
  python tts_generate.py input.txt --voice af_heart           # Pick a voice
  python tts_generate.py input.txt --voice bf_emma --speed 0.9  # Slower pace
  python tts_generate.py input.txt --list-voices              # Show all voices
  python tts_generate.py input.txt --output my_output         # Custom output folder

Voices (prefix = style):
  af_ = American Female    am_ = American Male
  bf_ = British Female     bm_ = British Male

Popular voices:
  af_heart, af_nova, af_sky, bf_emma, bf_isabella,
  am_adam, am_michael, bm_daniel, bm_george
"""

import argparse
import os
import sys
import time
from pathlib import Path

import tts_core


def print_progress(section, total_sections, paragraph, total_paragraphs):
    sys.stdout.write(f"\r  Section {section}/{total_sections} — Paragraph {paragraph}/{total_paragraphs}...")
    sys.stdout.flush()


def list_voices():
    print("Available Kokoro TTS voices:\n")
    print(f"  {'Voice ID':<20} {'Description'}")
    print(f"  {'--------':<20} {'-----------'}")
    for vid, desc in tts_core.get_voices().items():
        print(f"  {vid:<20} {desc}")
    print("\n  Tip: Try af_heart, bf_emma, am_adam, or bm_george")
    print("  Tip: Use --speed 0.9 for a slightly slower, more deliberate pace")


def main():
    parser = argparse.ArgumentParser(
        description="Convert text files to audio using Kokoro TTS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument("input", nargs="?", help="Path to input text file (.txt)")
    parser.add_argument("--voice", default="af_heart",
                        help="Voice ID (default: af_heart). Use --list-voices to see all")
    parser.add_argument("--speed", type=float, default=0.95,
                        help="Speed (default: 0.95, range: 0.5-2.0)")
    parser.add_argument("--output", default=None,
                        help="Output directory name (default: tts_<filename>)")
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

    input_path = Path(args.input)
    text = input_path.read_text(encoding="utf-8")
    file_stem = input_path.stem

    output_dir = args.output or f"tts_{file_stem}"
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", output_dir)

    lang_code = "a" if args.voice.startswith("a") else "b"

    print(f"\n  Local TTS Generator (Kokoro)\n{'='*40}")
    print(f"  Input:  {args.input}")
    print(f"  Voice:  {args.voice}")
    print(f"  Speed:  {args.speed}")
    print(f"  Lang:   {'American English' if lang_code == 'a' else 'British English'}")
    print(f"  Output: {output_dir}/")
    print()

    print("Loading Kokoro TTS model...")
    from kokoro import KPipeline
    pipe = KPipeline(lang_code=lang_code)

    start_time = time.time()
    result = tts_core.generate_audio(
        pipe=pipe,
        text=text,
        voice=args.voice,
        speed=args.speed,
        output_dir=output_dir,
        output_format=args.format,
        file_stem=file_stem,
        on_progress=print_progress,
    )
    print()

    elapsed = time.time() - start_time
    print(f"\n{'='*50}")
    print(f"  DONE!")
    print(f"  Total audio: {result['total_duration_seconds'] / 60:.1f} minutes")
    print(f"  Generated in: {elapsed:.1f}s")
    print(f"  Files in:    {result['output_dir']}/")
    print(f"{'='*50}")
    if result["output_files"]:
        print(f"\n  Play with:  afplay {result['output_files'][0]}")


if __name__ == "__main__":
    main()
