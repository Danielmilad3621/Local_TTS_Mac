"""
Local TTS Generator — Convert text/markdown files to high-quality audio.

Usage:
  python tts_generate.py input.txt                              # default voice, auto backend
  python tts_generate.py input.md --voice af_heart             # pick a voice
  python tts_generate.py input.txt --voice bf_emma --speed 0.9  # slower pace
  python tts_generate.py input.txt --backend mlx --normalize   # fast path + loudness norm
  python tts_generate.py input.txt --voice "af_heart:60,am_adam:40"  # weighted blend (torch)
  python tts_generate.py --list-voices                         # show all voices

Backends:
  auto   pick MLX on Apple Silicon, else PyTorch (default)
  mlx    MLX-Audio Kokoro (fast); torch  PyTorch kokoro (fallback, supports blends)

Voices (prefix = style):
  af_ = American Female    am_ = American Male
  bf_ = British Female     bm_ = British Male
"""

import argparse
import os
import sys
import time
from pathlib import Path

import tts_core
import notify
import progress as tts_progress
from backends import BackendUnavailable, get_backend, is_blend, parse_blend


def _env(name, default=None):
    v = os.environ.get(name)
    return v if v is not None and v != "" else default


def list_voices():
    print("Available Kokoro TTS voices:\n")
    print(f"  {'Voice ID':<20} {'Description'}")
    print(f"  {'--------':<20} {'-----------'}")
    for vid, desc in tts_core.get_voices().items():
        print(f"  {vid:<20} {desc}")
    print("\n  Tip: Try af_heart, bf_emma, am_adam, or bm_george")
    print("  Tip: Blend voices with --voice \"af_heart:60,am_adam:40\" (uses torch backend)")


def validate_voice(voice: str):
    """Validate a voice id or blend spec against the known voice set."""
    for name, _ in parse_blend(voice):
        if name not in tts_core.VOICES_INFO:
            valid = ", ".join(sorted(tts_core.VOICES_INFO))
            raise SystemExit(f"Error: unknown voice '{name}'. Valid: {valid}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert text/markdown files to audio using local TTS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("input", nargs="?", help="Path to input text/markdown file")
    parser.add_argument("--voice", default=_env("TTS_VOICE", "af_heart"),
                        help="Voice ID or blend (default: af_heart). --list-voices for all")
    parser.add_argument("--speed", type=float, default=0.95,
                        help="Speed (default: 0.95, range: 0.5-2.0)")
    parser.add_argument("--output", default=None,
                        help="Output directory name (default: tts_<filename>)")
    parser.add_argument("--format", choices=["wav", "mp3"], default="wav",
                        help="Output format (default: wav)")
    parser.add_argument("--backend", default=_env("TTS_BACKEND", "auto"),
                        choices=["auto", "torch", "mlx", "chatterbox", "mlx-dia", "mlx-csm"],
                        help="Synthesis backend (default: auto)")
    parser.add_argument("--model", default=_env("TTS_MODEL"),
                        help="Override model repo id (e.g. mlx-community/Kokoro-82M-bf16)")
    parser.add_argument("--ref-audio", default=_env("TTS_REF_AUDIO"),
                        help="Path to a ~10s reference WAV for voice cloning (chatterbox)")
    parser.add_argument("--normalize", action="store_true",
                        default=_env("TTS_NORMALIZE") == "1",
                        help="Loudness-normalize to -16 LUFS / -1 dBTP (needs ffmpeg)")
    parser.add_argument("--target-lufs", type=float, default=-16.0)
    parser.add_argument("--true-peak", type=float, default=-1.0)
    parser.add_argument("--no-clean-markdown", dest="clean", action="store_false",
                        help="Disable markdown stripping (default: enabled)")
    parser.add_argument("--max-chunk-chars", type=int, default=tts_core.DEFAULT_MAX_CHUNK_CHARS,
                        help=f"Sentence-split paragraphs longer than this (default: {tts_core.DEFAULT_MAX_CHUNK_CHARS})")
    parser.add_argument("--list-voices", action="store_true",
                        help="Show all available voices and exit")
    parser.set_defaults(clean=True)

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

    # chatterbox is a cloning model — its "voice" isn't a Kokoro VOICES_INFO id.
    if args.backend != "chatterbox":
        validate_voice(args.voice)

    input_path = Path(args.input)
    text = input_path.read_text(encoding="utf-8")
    file_stem = input_path.stem

    output_dir = args.output or f"tts_{file_stem}"
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", output_dir)

    lang_code = "a" if args.voice.startswith("a") else "b"

    # Build the backend (auto-downgrades to torch for blends / when MLX missing).
    try:
        backend = get_backend(args.backend, lang_code=lang_code, model=args.model,
                              device=_env("TTS_DEVICE"), voice=args.voice,
                              ref_audio=args.ref_audio)
    except BackendUnavailable as e:
        print(f"  {e}\n  Falling back to --backend torch...")
        backend = get_backend("torch", lang_code=lang_code)

    if args.normalize and not tts_core.ffmpeg_available():
        print("  Warning: --normalize requested but ffmpeg is not available; skipping normalization.")

    print(f"\n  Local TTS Generator\n{'='*40}")
    print(f"  Input:   {args.input}")
    print(f"  Voice:   {args.voice}")
    print(f"  Speed:   {args.speed}")
    print(f"  Backend: {backend.name}")
    print(f"  Lang:    {'American English' if lang_code == 'a' else 'British English'}")
    print(f"  Output:  {output_dir}/")
    print()

    if hasattr(backend, "warmup"):
        backend.warmup()

    # Pre-count sections so the progress bar has the right total.
    cleaned = tts_core.clean_markdown(text) if args.clean else text
    total_sections = len(tts_core.split_into_sections(cleaned))

    start_time = time.time()
    with tts_progress.section_paragraph_progress(total_sections) as on_progress:
        result = tts_core.generate_audio(
            backend=backend,
            text=text,
            voice=args.voice,
            speed=args.speed,
            output_dir=output_dir,
            output_format=args.format,
            file_stem=file_stem,
            on_progress=on_progress,
            clean=args.clean,
            max_chunk_chars=args.max_chunk_chars,
            post_process=tts_core.PostProcess(
                normalize=args.normalize,
                target_lufs=args.target_lufs,
                true_peak=args.true_peak,
            ),
        )

    elapsed = time.time() - start_time
    audio_min = result["total_duration_seconds"] / 60
    rtf = (result["total_duration_seconds"] / elapsed) if elapsed > 0 else 0
    print(f"\n{'='*50}")
    print(f"  DONE!  ({result['backend']})")
    print(f"  Total audio: {audio_min:.1f} minutes")
    print(f"  Generated in: {elapsed:.1f}s  ({rtf:.1f}x real-time)")
    fb = getattr(backend, "fallback_count", 0)
    if fb:
        ok = getattr(backend, "ok_count", 0)
        print(f"  Note: {fb}/{fb + ok} chunk(s) used torch fallback (MLX vocoder bug)")
    print(f"  Files in:    {result['output_dir']}/")
    print(f"{'='*50}")

    first = result["output_files"][0] if result["output_files"] else result["output_dir"]
    if result["output_files"]:
        print(f"\n  Play with:  afplay {first}")
    notify.notify(
        title="TTS complete",
        message=f"{file_stem} — {audio_min:.1f} min audio ready",
        sound=True,
        open_path=first,
    )


if __name__ == "__main__":
    main()
