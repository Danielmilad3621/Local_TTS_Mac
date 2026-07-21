"""Engine 1 — EGTTS V0.1 (OmarSamir/EGTTS-V0.1), an XTTS-v2 fine-tune for EGYPTIAN Arabic.

Runs on CPU (XTTS + MPS is known to hang). Uses the repo's bundled speaker_reference.wav
for voice conditioning. Reads ar_egy.txt, writes ../output/arabic_spike/egtts_egy.wav.
Must be run with the ISOLATED venv-egtts (coqui-tts + transformers 4.44.x).
"""
from __future__ import annotations

import pathlib
import re
import time

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download

from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts

HERE = pathlib.Path(__file__).parent
OUT = HERE.parent / "output" / "arabic_spike"
OUT.mkdir(parents=True, exist_ok=True)
REPO = "OmarSamir/EGTTS-V0.1"
MAX_CHARS = 160  # XTTS Arabic char_limit is 166; stay just under


def chunk_arabic(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Split Arabic text into <=max_chars pieces at sentence/clause boundaries.

    We do this ourselves so we can pass enable_text_splitting=False (avoids the
    spacy dependency XTTS's own splitter requires).
    """
    # Split after Arabic/Latin sentence enders and clause markers, keep the delimiter.
    parts = re.split(r"(?<=[\.\!\؟\؛\:\n])\s+", text.strip())
    chunks: list[str] = []
    cur = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        cand = f"{cur} {part}".strip() if cur else part
        if len(cand) > max_chars and cur:
            chunks.append(cur)
            cur = part
        else:
            cur = cand
    if cur:
        chunks.append(cur)
    # Hard wrap any over-long chunk on whitespace.
    bounded: list[str] = []
    for c in chunks:
        if len(c) <= max_chars:
            bounded.append(c)
            continue
        line = ""
        for w in c.split():
            cw = f"{line} {w}".strip()
            if len(cw) > max_chars and line:
                bounded.append(line)
                line = w
            else:
                line = cw
        if line:
            bounded.append(line)
    return bounded or [text]


def main() -> int:
    text = (HERE / "ar_egy.txt").read_text(encoding="utf-8").strip()

    print(f"[egtts] downloading {REPO} (~1.8 GB first run) ...", flush=True)
    repo_dir = snapshot_download(REPO)

    print("[egtts] loading XTTS fine-tune (CPU) ...", flush=True)
    t0 = time.perf_counter()
    config = XttsConfig()
    config.load_json(str(pathlib.Path(repo_dir) / "config.json"))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=repo_dir, use_deepspeed=False)
    model.cpu()
    print(f"[egtts] loaded in {time.perf_counter()-t0:.1f}s", flush=True)

    speaker_wav = str(pathlib.Path(repo_dir) / "speaker_reference.wav")
    gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(audio_path=[speaker_wav])

    chunks = chunk_arabic(text)
    print(f"[egtts] synthesizing (Egyptian) — {len(chunks)} chunk(s) ...", flush=True)
    sr = 24000
    gap = np.zeros(int(0.3 * sr), dtype=np.float32)
    pieces: list[np.ndarray] = []
    t1 = time.perf_counter()
    for i, ch in enumerate(chunks, 1):
        out = model.inference(
            ch,
            "ar",
            gpt_cond_latent,
            speaker_embedding,
            temperature=0.7,
            enable_text_splitting=False,
        )
        pieces.append(np.asarray(out["wav"], dtype=np.float32).reshape(-1))
        pieces.append(gap)
        print(f"[egtts]   chunk {i}/{len(chunks)} done", flush=True)
    gen_s = time.perf_counter() - t1

    wav = np.concatenate(pieces) if pieces else np.zeros(1, dtype=np.float32)
    dest = OUT / "egtts_egy.wav"
    sf.write(str(dest), wav, sr)
    dur = len(wav) / sr
    rtf = dur / gen_s if gen_s else 0
    print(f"[egtts] wrote {dest}  ({dur:.1f}s audio @ {sr} Hz, gen {gen_s:.1f}s, {rtf:.1f}x realtime)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
