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
import numpy as np
import soundfile as sf
from pathlib import Path


SAMPLE_RATE = 24000
PAUSE_BETWEEN_SENTENCES = 0.35   # seconds of silence between segments
PAUSE_BETWEEN_PARAGRAPHS = 0.8   # seconds of silence between paragraphs
PAUSE_BETWEEN_SECTIONS = 2.0     # seconds of silence between sections


def make_silence(duration_sec):
    return np.zeros(int(SAMPLE_RATE * duration_sec), dtype=np.float32)


def split_into_sections(text):
    """Split text by section markers (Chapter X, CHAPTER X, or --- separators)."""
    import re
    parts = re.split(r'\n(?=(?:Chapter|CHAPTER)\s+\d+|(?:Chapter|CHAPTER)\s+[IVXLC]+|---+)', text)
    sections = []
    for part in parts:
        stripped = part.strip()
        if stripped:
            sections.append(stripped)
    return sections if len(sections) > 1 else [text]


def split_into_paragraphs(text):
    """Split text into paragraphs by double newlines."""
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    return paragraphs


def list_voices():
    print("Available Kokoro TTS voices:\n")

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

    print(f"  {'Voice ID':<20} {'Description'}")
    print(f"  {'--------':<20} {'-----------'}")
    for vid, desc in voices_info.items():
        print(f"  {vid:<20} {desc}")

    print("\n  Tip: Try af_heart, bf_emma, am_adam, or bm_george")
    print("  Tip: Use --speed 0.9 for a slightly slower, more deliberate pace")


def generate_audio(input_file, voice, speed, output_dir, output_format):
    from kokoro import KPipeline

    text = Path(input_file).read_text(encoding="utf-8")
    file_name = Path(input_file).stem

    lang_code = "a" if voice.startswith("a") else "b"

    print(f"  Input:  {input_file}")
    print(f"  Voice:  {voice}")
    print(f"  Speed:  {speed}")
    print(f"  Lang:   {'American English' if lang_code == 'a' else 'British English'}")
    print(f"  Output: {output_dir}/")
    print()

    print("Loading Kokoro TTS model...")
    pipe = KPipeline(lang_code=lang_code)

    sections = split_into_sections(text)
    total_sections = len(sections)
    print(f"Found {total_sections} section(s)\n")

    os.makedirs(output_dir, exist_ok=True)

    all_output_files = []
    total_duration = 0

    for sec_idx, section_text in enumerate(sections):
        sec_num = sec_idx + 1
        print(f"--- Section {sec_num}/{total_sections} ---")
        sec_start = time.time()

        paragraphs = split_into_paragraphs(section_text)
        audio_segments = []

        for p_idx, paragraph in enumerate(paragraphs):
            if not paragraph.strip():
                continue

            sys.stdout.write(f"\r  Paragraph {p_idx + 1}/{len(paragraphs)}...")
            sys.stdout.flush()

            para_segments = []
            for _, _, audio in pipe(paragraph, voice=voice, speed=speed):
                para_segments.append(audio.numpy() if hasattr(audio, 'numpy') else np.array(audio))
                para_segments.append(make_silence(PAUSE_BETWEEN_SENTENCES))

            if para_segments:
                para_segments[-1] = make_silence(PAUSE_BETWEEN_PARAGRAPHS)
                audio_segments.extend(para_segments)

        print()

        if not audio_segments:
            print(f"  (empty section, skipping)")
            continue

        section_audio = np.concatenate(audio_segments)
        sec_duration = len(section_audio) / SAMPLE_RATE

        if total_sections == 1:
            out_filename = f"{file_name}.wav"
        else:
            out_filename = f"{file_name}_part{sec_num:02d}.wav"

        out_path = os.path.join(output_dir, out_filename)
        sf.write(out_path, section_audio, SAMPLE_RATE)

        sec_elapsed = time.time() - sec_start
        total_duration += sec_duration
        all_output_files.append(out_path)

        print(f"  Saved: {out_path}")
        print(f"  Duration: {sec_duration / 60:.1f} min | Generated in {sec_elapsed:.1f}s "
              f"(RTF: {sec_elapsed / sec_duration:.2f}x)\n")

    # Convert to MP3 if requested
    if output_format == "mp3":
        print("Converting to MP3...")
        mp3_files = []
        for wav_path in all_output_files:
            mp3_path = wav_path.replace(".wav", ".mp3")
            os.system(f'ffmpeg -y -i "{wav_path}" -codec:a libmp3lame -qscale:a 2 "{mp3_path}" 2>/dev/null')
            if os.path.exists(mp3_path):
                mp3_files.append(mp3_path)
                os.remove(wav_path)
                print(f"  {mp3_path}")
        all_output_files = mp3_files

    # Merge into a single file if multiple sections
    if total_sections > 1 and all_output_files:
        print("\nMerging into single file...")
        full_audio = []
        for f_path in all_output_files:
            data, _ = sf.read(f_path if f_path.endswith('.wav') else f_path)
            full_audio.append(data)
            full_audio.append(make_silence(PAUSE_BETWEEN_SECTIONS))

        full_path = os.path.join(output_dir, f"{file_name}_full.wav")
        sf.write(full_path, np.concatenate(full_audio), SAMPLE_RATE)

        if output_format == "mp3":
            mp3_full = full_path.replace(".wav", ".mp3")
            os.system(f'ffmpeg -y -i "{full_path}" -codec:a libmp3lame -qscale:a 2 "{mp3_full}" 2>/dev/null')
            if os.path.exists(mp3_full):
                os.remove(full_path)
                full_path = mp3_full

        print(f"  Combined: {full_path}")

    # Summary
    print(f"\n{'='*50}")
    print(f"  DONE!")
    print(f"  Total audio: {total_duration / 60:.1f} minutes")
    print(f"  Files in:    {output_dir}/")
    print(f"{'='*50}")
    if all_output_files:
        print(f"\n  Play with:  afplay {all_output_files[0]}")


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

    output_dir = args.output or f"tts_{Path(args.input).stem}"
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", output_dir)

    print(f"\n  Local TTS Generator (Kokoro)\n{'='*40}")
    generate_audio(args.input, args.voice, args.speed, output_dir, args.format)


if __name__ == "__main__":
    main()
