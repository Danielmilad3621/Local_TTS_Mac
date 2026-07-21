#!/usr/bin/env python3
"""english_batch.py — synthesize many English clips with ONE Kokoro load.

Runs in the project's MAIN venv. Reads a manifest of {gidx, text} items, loads
the Kokoro MLX backend once, and writes one 24 kHz mono WAV per item:
    <out_dir>/en_<gidx>.wav
Robust per-item: a failure is logged and skipped, never aborts the batch.

    venv/bin/python english_batch.py manifest.json out_dir \
        --voice af_heart --speed 0.95
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import traceback

import numpy as np
import soundfile as sf

PROJECT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from backends import get_backend  # noqa: E402
from tts_core import SAMPLE_RATE, make_silence, split_long_paragraph  # noqa: E402

INTER_CHUNK_PAUSE = 0.18  # seconds between sentence chunks of one long run


def synth_one(backend, text: str, voice: str, speed: float) -> np.ndarray:
    """Synthesize one run, sentence-chunked so we never exceed Kokoro's budget."""
    pieces: list[np.ndarray] = []
    for chunk in split_long_paragraph(text, max_chars=480):
        chunk = chunk.strip()
        if not chunk:
            continue
        for audio in backend.synthesize(chunk, voice=voice, speed=speed):
            pieces.append(np.asarray(audio, dtype=np.float32))
            pieces.append(make_silence(INTER_CHUNK_PAUSE))
    if pieces:
        pieces.pop()  # drop trailing pause
    return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch English synthesis (Kokoro MLX).")
    ap.add_argument("manifest")
    ap.add_argument("out_dir")
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--speed", type=float, default=0.95)
    ap.add_argument("--backend", default="mlx")
    args = ap.parse_args()

    items = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[en] loading Kokoro backend ({args.backend}, voice={args.voice}) …", flush=True)
    backend = get_backend(args.backend, lang_code="a", voice=args.voice)

    results: dict[str, dict] = {}
    total = len(items)
    for n, it in enumerate(items, 1):
        gidx = it["gidx"]
        text = it["text"]
        out = out_dir / f"en_{gidx}.wav"
        try:
            audio = synth_one(backend, text, args.voice, args.speed)
            if audio.size == 0:
                raise ValueError("empty audio")
            sf.write(str(out), audio, SAMPLE_RATE)
            dur = round(len(audio) / SAMPLE_RATE, 2)
            results[str(gidx)] = {"file": str(out), "dur": dur, "ok": True}
            print(f"[en] {n}/{total} gidx={gidx} {dur:.1f}s  {text[:50]!r}", flush=True)
        except Exception as exc:  # noqa: BLE001
            results[str(gidx)] = {"file": None, "ok": False, "error": str(exc)}
            print(f"[en] {n}/{total} gidx={gidx} FAILED: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc()

    res_path = out_dir / "en_results.json"
    res_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = sum(1 for r in results.values() if r["ok"])
    print(f"[en] done: {ok}/{total} ok -> {res_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
