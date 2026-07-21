"""Engine 2 — OuteTTS 1.0 (1B) via mlx-audio (MLX-native, Apple-GPU). MSA Arabic.

Uses the model's built-in default speaker (no reference WAV needed). Reads ar_msa.txt,
writes ../output/arabic_spike/outetts_msa.wav. Prints a real-time-factor (RTF) line.
"""
from __future__ import annotations

import pathlib
import time

import numpy as np
import soundfile as sf

HERE = pathlib.Path(__file__).parent
OUT = HERE.parent / "output" / "arabic_spike"
OUT.mkdir(parents=True, exist_ok=True)
REPO = "OuteAI/Llama-OuteTTS-1.0-1B"


def main() -> int:
    from mlx_audio.tts.utils import load_model

    text = (HERE / "ar_msa.txt").read_text(encoding="utf-8").strip()
    print(f"[outetts] loading {REPO} (first run downloads ~1-2 GB) ...", flush=True)
    t0 = time.perf_counter()
    model = load_model(REPO)
    print(f"[outetts] loaded in {time.perf_counter()-t0:.1f}s; synthesizing ...", flush=True)

    t1 = time.perf_counter()
    segments = []
    sr = 24000
    for result in model.generate(text=text, voice=None, temperature=0.4, verbose=False):
        sr = getattr(result, "sample_rate", sr)
        audio = result.audio if hasattr(result, "audio") else result
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        segments.append(arr)
    gen_s = time.perf_counter() - t1

    if not segments:
        print("[outetts] ERROR: no audio produced")
        return 1
    audio = np.concatenate(segments)
    dur = len(audio) / sr
    dest = OUT / "outetts_msa.wav"
    sf.write(str(dest), audio, sr)
    rtf = dur / gen_s if gen_s else 0
    print(f"[outetts] wrote {dest}  ({dur:.1f}s audio @ {sr} Hz, gen {gen_s:.1f}s, {rtf:.1f}x realtime)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
