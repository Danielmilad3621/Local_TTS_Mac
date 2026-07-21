#!/usr/bin/env python3
"""narrate.py — bilingual (English + Arabic) narration of a Markdown note.

Pipeline:
  1. segment.py          -> ordered single-language segments (en | ar)
  2. english_batch.py    -> Kokoro (MLX) clips, run in the MAIN venv
  3. arabic_batch.py     -> Habibi-TTS clips, run in arabic_spike/venv-habibi
  4. stitch              -> level-match each clip, insert structured pauses,
                            concatenate in reading order, loudness-normalize,
                            export one MP3 (+ optional per-section MP3s).

English goes to the local Kokoro engine (the /tts skill's engine); Arabic goes
to the local Habibi engine in the arabic_spike. Everything is on-device.

Run with the MAIN venv python:
  venv/bin/python bilingual/narrate.py "/path/lesson.md" --out "/path/lesson.mp3"
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys

import numpy as np
import soundfile as sf

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))

from segment import build_segments  # noqa: E402
from tts_core import (  # noqa: E402
    SAMPLE_RATE,
    ffmpeg_available,
    make_silence,
    normalize_wav,
    wav_to_mp3,
)

ARABIC_VENV = PROJECT / "arabic_spike" / "venv-habibi" / "bin" / "python"
DEFAULT_REF = PROJECT / "arabic_spike" / "ref_salma.wav"
DEFAULT_REF_TXT = PROJECT / "arabic_spike" / "ref_text.txt"

# Structured pauses (seconds)
PAUSE_SECTION = 1.20    # between ## sections
PAUSE_BLOCK = 0.50      # between paragraphs / list items / table rows
PAUSE_UTTER = 0.32      # between utterances within the same block
PAUSE_LANGSWITCH = 0.16  # between language runs inside one utterance
LEAD_SILENCE = 0.40
TARGET_RMS = 0.085      # per-clip loudness match across the two engines
PEAK_CEIL = 0.97


def normalize_arabic_numbers(text: str) -> str:
    """Convert digits to Arabic words (Habibi mis-reads bare digits)."""
    try:
        from num2words import num2words
    except ImportError:
        return text
    text = text.translate({ord("٠") + i: str(i) for i in range(10)})
    return re.sub(r"\d+", lambda m: num2words(int(m.group()), lang="ar"), text)


def level_match(audio: np.ndarray) -> np.ndarray:
    """Scale a clip toward a common RMS, clamped to avoid clipping."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        return audio
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < 1e-5:
        return audio
    gain = TARGET_RMS / rms
    peak = float(np.max(np.abs(audio)))
    if peak * gain > PEAK_CEIL:
        gain = PEAK_CEIL / max(peak, 1e-6)
    return (audio * gain).astype(np.float32)


def gap_before(prev, cur) -> float:
    """Silence (s) to insert before segment `cur`, given the previous one."""
    if prev is None:
        return LEAD_SILENCE
    if cur.section_idx != prev.section_idx:
        return PAUSE_SECTION
    if cur.block_id != prev.block_id:
        return PAUSE_BLOCK
    if cur.utt_idx != prev.utt_idx:
        return PAUSE_UTTER
    return PAUSE_LANGSWITCH


def run(cmd: list[str], cwd: pathlib.Path | None = None) -> None:
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
    if proc.returncode != 0:
        sys.exit(f"ERROR: subprocess failed ({proc.returncode}): {cmd[0]}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Bilingual EN+AR narration of a markdown note.")
    ap.add_argument("md", help="path to the .md file")
    ap.add_argument("--out", help="final mp3 path (default: <note>.mp3 next to source)")
    ap.add_argument("--workdir", default=None, help="scratch dir for clips (default: temp)")
    ap.add_argument("--en-voice", default="af_heart")
    ap.add_argument("--en-speed", type=float, default=0.95)
    ap.add_argument("--ar-ref", default=str(DEFAULT_REF))
    ap.add_argument("--ar-ref-text", default=None)
    ap.add_argument("--ar-dialect", default="EGY")
    ap.add_argument("--ar-nfe", type=int, default=32)
    ap.add_argument("--ar-speed", type=float, default=1.0)
    ap.add_argument("--per-section", action="store_true",
                    help="also export one mp3 per ## section")
    ap.add_argument("--limit", type=int, default=0, help="only first N segments (testing)")
    ap.add_argument("--sections", default="", help="comma list of section_idx to keep (testing)")
    ap.add_argument("--skip-synth", action="store_true",
                    help="reuse existing clips in workdir, only re-stitch")
    args = ap.parse_args()

    md_path = pathlib.Path(args.md)
    md = md_path.read_text(encoding="utf-8")
    segments = build_segments(md)

    if args.sections:
        keep = {int(x) for x in args.sections.split(",") if x.strip()}
        segments = [s for s in segments if s.section_idx in keep]
    if args.limit:
        segments = segments[: args.limit]
    if not segments:
        sys.exit("no segments to speak")

    workdir = pathlib.Path(args.workdir) if args.workdir else (
        pathlib.Path("/private/tmp") / f"narrate_{md_path.stem}")
    clips = workdir / "clips"
    clips.mkdir(parents=True, exist_ok=True)

    en_items = [{"gidx": s.gidx, "text": s.text} for s in segments if s.lang == "en"]
    ar_items = [{"gidx": s.gidx, "text": normalize_arabic_numbers(s.text)}
                for s in segments if s.lang == "ar"]

    (workdir / "en_manifest.json").write_text(
        json.dumps(en_items, ensure_ascii=False, indent=1), encoding="utf-8")
    (workdir / "ar_manifest.json").write_text(
        json.dumps(ar_items, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"segments={len(segments)}  en={len(en_items)}  ar={len(ar_items)}")
    print(f"workdir={workdir}")

    ref_text = args.ar_ref_text
    if ref_text is None:
        ref_text = (DEFAULT_REF_TXT.read_text(encoding="utf-8").strip()
                    if DEFAULT_REF_TXT.exists() else "")

    if not args.skip_synth:
        print("\n=== English (Kokoro MLX) ===", flush=True)
        if en_items:
            run([sys.executable, str(HERE / "english_batch.py"),
                 str(workdir / "en_manifest.json"), str(clips),
                 "--voice", args.en_voice, "--speed", str(args.en_speed)])
        print("\n=== Arabic (Habibi-TTS) ===", flush=True)
        if ar_items:
            if not ARABIC_VENV.exists():
                sys.exit(f"Arabic venv not found: {ARABIC_VENV}")
            run([str(ARABIC_VENV), str(HERE / "arabic_batch.py"),
                 str(workdir / "ar_manifest.json"), str(clips),
                 "--ref", args.ar_ref, "--ref-text", ref_text,
                 "--dialect", args.ar_dialect, "--nfe", str(args.ar_nfe),
                 "--speed", str(args.ar_speed)])

    # ----- stitch ----------------------------------------------------------- #
    print("\n=== Stitching ===", flush=True)
    timeline: list[np.ndarray] = []
    per_section: dict[int, list[np.ndarray]] = {}
    prev = None
    missing = []
    for s in segments:
        clip_path = clips / f"{s.lang}_{s.gidx}.wav"
        gap = gap_before(prev, s)
        if not clip_path.exists():
            missing.append(s.gidx)
            audio = make_silence(0.25)
        else:
            data, sr = sf.read(str(clip_path))
            if data.ndim > 1:
                data = data.mean(axis=1)
            if sr != SAMPLE_RATE:  # both engines are 24k; guard anyway
                import math
                idx = (np.arange(int(len(data) * SAMPLE_RATE / sr)) * sr / SAMPLE_RATE).astype(int)
                data = data[np.clip(idx, 0, len(data) - 1)]
            audio = level_match(data)
        sil = make_silence(gap)
        timeline.append(sil)
        timeline.append(audio)
        per_section.setdefault(s.section_idx, []).append(sil)
        per_section[s.section_idx].append(audio)
        prev = s

    full = np.concatenate(timeline) if timeline else np.zeros(0, dtype=np.float32)
    full_wav = workdir / "full.wav"
    sf.write(str(full_wav), full, SAMPLE_RATE)
    dur = len(full) / SAMPLE_RATE
    print(f"  stitched {dur/60:.1f} min ({len(segments)} segments, {len(missing)} missing clips)")

    if ffmpeg_available():
        normalize_wav(str(full_wav))

    # destination
    if args.out:
        dest = pathlib.Path(args.out).expanduser()
    else:
        dest = md_path.with_suffix(".mp3")
    dest.parent.mkdir(parents=True, exist_ok=True)

    if ffmpeg_available() and dest.suffix.lower() == ".mp3":
        ok = wav_to_mp3(str(full_wav), str(dest), remove_wav=False)
        if not ok:
            dest = dest.with_suffix(".wav")
            sf.write(str(dest), full, SAMPLE_RATE)
    else:
        dest = dest.with_suffix(".wav")
        sf.write(str(dest), full, SAMPLE_RATE)

    section_files = []
    if args.per_section:
        sec_dir = dest.parent / f"{dest.stem}_sections"
        sec_dir.mkdir(exist_ok=True)
        for sidx in sorted(per_section):
            arr = np.concatenate(per_section[sidx])
            sw = sec_dir / f"section_{sidx:02d}.wav"
            sf.write(str(sw), arr, SAMPLE_RATE)
            if ffmpeg_available():
                normalize_wav(str(sw))
                sm = sw.with_suffix(".mp3")
                if wav_to_mp3(str(sw), str(sm)):
                    sw = sm
            section_files.append(str(sw))

    result = {
        "output": str(dest),
        "duration_seconds": round(dur, 1),
        "duration_min": round(dur / 60, 1),
        "segments": len(segments),
        "en": len(en_items),
        "ar": len(ar_items),
        "missing_clips": missing,
        "section_files": section_files,
        "workdir": str(workdir),
    }
    print("\nRESULT: " + json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
