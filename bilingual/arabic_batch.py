#!/usr/bin/env python3
"""arabic_batch.py — synthesize many Arabic clips with ONE Habibi-TTS load.

MUST run in arabic_spike/venv-habibi (isolated torch stack). Mirrors how
habibi_tts.infer.infer_cli resolves and loads the Specialized/EGY model, but
loads the model + vocoder + reference voice ONCE and then loops over a manifest
of {gidx, text} items, writing one 24 kHz mono WAV per item:
    <out_dir>/ar_<gidx>.wav
Per-item failures are logged and skipped, never aborting the batch.

    venv-habibi/bin/python arabic_batch.py manifest.json out_dir \
        --ref ref_salma.wav --ref-text "..." --dialect EGY --nfe 32
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import traceback

import soundfile as sf
from cached_path import cached_path
from hydra.utils import get_class
from omegaconf import OmegaConf
from importlib.resources import files

from f5_tts.infer.utils_infer import (
    load_model,
    load_vocoder,
    preprocess_ref_audio_text,
    remove_silence_for_generated_wav,
)
from habibi_tts.infer.utils_infer import (
    cfg_strength,
    cross_fade_duration,
    device as DEFAULT_DEVICE,
    fix_duration,
    infer_process,
    nfe_step as DEFAULT_NFE,
    speed as DEFAULT_SPEED,
    sway_sampling_coef,
    target_rms,
)

# Specialized dialect -> checkpoint step (from infer_cli.py)
_CKPT_STEP = {"MSA": 200000, "SAU": 200000,
              "UAE": 100000, "ALG": 100000, "IRQ": 100000, "EGY": 100000, "MAR": 100000}


def load_engine(dialect: str, device: str):
    """Resolve + load the Specialized model and vocoder once. Returns everything
    infer_process needs."""
    model_cfg = OmegaConf.load(str(files("f5_tts").joinpath("configs/F5TTS_v1_Base.yaml")))
    model_cls = get_class(f"f5_tts.model.{model_cfg.model.backbone}")
    model_arc = model_cfg.model.arch
    vocoder_name = model_cfg.model.mel_spec.mel_spec_type

    step = _CKPT_STEP[dialect]
    ckpt_file = str(cached_path(f"hf://SWivid/Habibi-TTS/Specialized/{dialect}/model_{step}.safetensors"))
    vocab_file = str(cached_path(f"hf://SWivid/Habibi-TTS/Specialized/{dialect}/vocab.txt"))
    print(f"[ar] loading Specialized/{dialect} model on {device} …", flush=True)
    ema_model = load_model(model_cls, model_arc, ckpt_file,
                           mel_spec_type=vocoder_name, vocab_file=vocab_file, device=device)
    vocoder = load_vocoder(vocoder_name=vocoder_name, is_local=False, device=device)
    return ema_model, vocoder, vocoder_name


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch Arabic synthesis (Habibi-TTS).")
    ap.add_argument("manifest")
    ap.add_argument("out_dir")
    ap.add_argument("--ref", required=True, help="reference voice WAV")
    ap.add_argument("--ref-text", default="", help="transcript of the reference WAV")
    ap.add_argument("--dialect", default="EGY", choices=list(_CKPT_STEP))
    ap.add_argument("--nfe", type=int, default=DEFAULT_NFE)
    ap.add_argument("--speed", type=float, default=DEFAULT_SPEED)
    ap.add_argument("--device", default=DEFAULT_DEVICE)
    ap.add_argument("--no-remove-silence", action="store_true")
    args = ap.parse_args()

    items = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ema_model, vocoder, vocoder_name = load_engine(args.dialect, args.device)
    print("[ar] preprocessing reference voice …", flush=True)
    ref_audio, ref_text = preprocess_ref_audio_text(args.ref, args.ref_text)

    results: dict[str, dict] = {}
    total = len(items)
    for n, it in enumerate(items, 1):
        gidx = it["gidx"]
        text = it["text"].strip()
        out = out_dir / f"ar_{gidx}.wav"
        try:
            # ensure a terminal mark so prosody settles on short runs
            if text and text[-1] not in ".؟!?،,:":
                text = text + "."
            audio, sr, _ = infer_process(
                ref_audio, ref_text, text, ema_model, vocoder,
                mel_spec_type=vocoder_name, target_rms=target_rms,
                cross_fade_duration=cross_fade_duration, nfe_step=args.nfe,
                cfg_strength=cfg_strength, sway_sampling_coef=sway_sampling_coef,
                speed=args.speed, fix_duration=fix_duration, device=args.device,
                dialect_id=None,
            )
            sf.write(str(out), audio, sr)
            if not args.no_remove_silence:
                try:
                    remove_silence_for_generated_wav(str(out))
                except Exception:  # noqa: BLE001 — trimming is best-effort
                    pass
            dur = round(len(audio) / sr, 2)
            results[str(gidx)] = {"file": str(out), "dur": dur, "ok": True}
            print(f"[ar] {n}/{total} gidx={gidx} {dur:.1f}s  {it['text'][:40]!r}", flush=True)
        except Exception as exc:  # noqa: BLE001
            results[str(gidx)] = {"file": None, "ok": False, "error": str(exc)}
            print(f"[ar] {n}/{total} gidx={gidx} FAILED: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc()

    res_path = out_dir / "ar_results.json"
    res_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = sum(1 for r in results.values() if r["ok"])
    print(f"[ar] done: {ok}/{total} ok -> {res_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
