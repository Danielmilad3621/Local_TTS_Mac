"""Batch generate audiobook chapters from a directory of text/markdown files.

Usage:
  python batch.py /path/to/book/chapters/
  python batch.py /path/to/book/chapters/ --voice am_adam --speed 0.9
  python batch.py /path/to/book/chapters/ --output /path/to/output/ --backend mlx --normalize

Each .txt file (recursively) becomes an audio file via the shared tts_core
pipeline (markdown cleaning, chunking, optional loudness normalization). Files
already generated are skipped automatically.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import tts_core
import notify
from backends import BackendUnavailable, get_backend, parse_blend

try:
    from rich.progress import (BarColumn, Progress, SpinnerColumn, TaskProgressColumn,
                               TextColumn, TimeRemainingColumn)
    _RICH = True
except Exception:
    _RICH = False


def _env(name, default=None):
    v = os.environ.get(name)
    return v if v else default


def validate_voice(voice: str):
    for name, _ in parse_blend(voice):
        if name not in tts_core.VOICES_INFO:
            raise SystemExit(f"Error: unknown voice '{name}'")


def main():
    parser = argparse.ArgumentParser(
        description="Batch generate audiobook chapters from a directory of .txt/.md files"
    )
    parser.add_argument("input_dir", help="Directory containing .txt files")
    parser.add_argument("--voice", default=_env("TTS_VOICE", "af_heart"), help="Voice ID or blend")
    parser.add_argument("--speed", type=float, default=0.95, help="Narration speed (default: 0.95)")
    parser.add_argument("--output", default=None,
                        help="Output directory (default: audio next to txt files)")
    parser.add_argument("--format", choices=["wav", "mp3"], default="wav")
    parser.add_argument("--backend", default=_env("TTS_BACKEND", "auto"),
                        choices=["auto", "torch", "mlx", "chatterbox", "mlx-dia", "mlx-csm"])
    parser.add_argument("--model", default=_env("TTS_MODEL"))
    parser.add_argument("--ref-audio", default=_env("TTS_REF_AUDIO"),
                        help="Path to a ~10s reference WAV for voice cloning (chatterbox)")
    parser.add_argument("--normalize", action="store_true", default=_env("TTS_NORMALIZE") == "1")
    parser.add_argument("--no-clean-markdown", dest="clean", action="store_false")
    parser.add_argument("--max-chunk-chars", type=int, default=tts_core.DEFAULT_MAX_CHUNK_CHARS)
    parser.set_defaults(clean=True)
    args = parser.parse_args()

    if args.backend != "chatterbox":   # chatterbox cloning voice isn't a VOICES_INFO id
        validate_voice(args.voice)

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        print(f"Error: {input_dir} is not a directory")
        sys.exit(1)

    txt_files = sorted(input_dir.rglob("*.txt")) + sorted(input_dir.rglob("*.md"))
    if not txt_files:
        print(f"No .txt/.md files found in {input_dir}")
        sys.exit(1)

    lang_code = "a" if args.voice.startswith("a") else "b"

    print("=" * 55)
    print("  Batch Audiobook Generation")
    print(f"  Voice: {args.voice}  |  Speed: {args.speed}  |  Format: {args.format}")
    print(f"  Chapters: {len(txt_files)}")
    print(f"  Source: {input_dir}")
    print("=" * 55)

    try:
        backend = get_backend(args.backend, lang_code=lang_code, model=args.model,
                              device=_env("TTS_DEVICE"), voice=args.voice,
                              ref_audio=args.ref_audio)
    except BackendUnavailable as e:
        print(f"  {e}\n  Falling back to torch backend...")
        backend = get_backend("torch", lang_code=lang_code)
    print(f"  Backend: {backend.name}")
    if args.normalize and not tts_core.ffmpeg_available():
        print("  Warning: --normalize requested but ffmpeg unavailable; skipping.")
    if hasattr(backend, "warmup"):
        backend.warmup()

    post = tts_core.PostProcess(normalize=args.normalize)
    total_start = time.time()
    total_duration = 0.0
    completed = 0

    progress = Progress(
        SpinnerColumn(), TextColumn("[bold]{task.description}"), BarColumn(),
        TaskProgressColumn(), TimeRemainingColumn(),
    ) if _RICH else None

    def run_one(txt_path, chap_task, para_task):
        nonlocal total_duration, completed
        name = txt_path.stem
        if args.output:
            rel = txt_path.relative_to(input_dir)
            out_dir = (Path(args.output) / rel.parent)
        else:
            out_dir = txt_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        primary = out_dir / f"{name}.{args.format}"

        if primary.exists():
            completed += 1
            return

        def on_progress(section, total_s, paragraph, total_p):
            if progress is not None and para_task is not None:
                if paragraph == 1:
                    progress.reset(para_task, total=max(total_p, 1),
                                   description=f"  {name[:28]}")
                progress.update(para_task, completed=paragraph)

        text = txt_path.read_text(encoding="utf-8")
        result = tts_core.generate_audio(
            backend=backend, text=text, voice=args.voice, speed=args.speed,
            output_dir=str(out_dir), output_format=args.format, file_stem=name,
            on_progress=on_progress, clean=args.clean,
            max_chunk_chars=args.max_chunk_chars, post_process=post,
        )
        total_duration += result["total_duration_seconds"]
        completed += 1
        if result["output_files"]:
            notify.notify("Chapter ready", f"{name} ({result['total_duration_seconds']/60:.1f} min)",
                          sound=False, open_path=result["output_files"][0])

    if progress is not None:
        with progress:
            chap_task = progress.add_task("Chapters", total=len(txt_files))
            para_task = progress.add_task("  (paragraphs)", total=1)
            for txt_path in txt_files:
                run_one(txt_path, chap_task, para_task)
                progress.update(chap_task, advance=1)
    else:
        for txt_path in txt_files:
            run_one(txt_path, None, None)

    total_elapsed = time.time() - total_start
    print(f"\n{'=' * 55}")
    print("  ALL DONE!")
    if total_duration > 0:
        print(f"  Total audio:    {total_duration/60:.1f} minutes ({total_duration/3600:.1f} hours)")
        print(f"  Total time:     {total_elapsed/60:.1f} minutes")
        print(f"  Avg RTF:        {total_duration/total_elapsed:.2f}x real-time")
    print(f"{'=' * 55}")
    notify.notify("Batch complete", f"{completed} chapters, {total_duration/60:.1f} min total",
                  sound=True, open_path=args.output or str(input_dir))


if __name__ == "__main__":
    main()
