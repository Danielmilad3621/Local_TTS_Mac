"""PyTorch Kokoro backend — wraps the original `kokoro` KPipeline.

This is the reference / fallback backend. It reproduces the exact behavior the
project had before the backend refactor (kokoro KPipeline + `for _,_,audio in
pipe(...)`), and additionally supports weighted voice blends.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

from .base import SAMPLE_RATE, BackendUnavailable, is_blend, parse_blend, to_numpy_24k


class TorchKokoroBackend:
    name = "torch"
    sample_rate = SAMPLE_RATE

    def __init__(self, lang_code: str = "a", device: str | None = None):
        try:
            from kokoro import KPipeline
        except Exception as e:  # pragma: no cover - import guard
            raise BackendUnavailable(f"kokoro not importable: {e}") from e
        # device=None lets kokoro/torch pick (CPU by default on this stack).
        # MPS is opt-in only (TTS_DEVICE=mps) because it crashes on long strings.
        self._pipe = KPipeline(lang_code=lang_code, device=device)
        self._blend_cache: dict[str, "object"] = {}

    def supports_blend(self) -> bool:
        return True

    def available_voices(self) -> dict[str, str]:
        try:
            from tts_core import VOICES_INFO
            return dict(VOICES_INFO)
        except Exception:
            return {}

    def _resolve_voice(self, voice: str):
        """Return either a voice-id string (single voice) or a weighted blend tensor."""
        if not is_blend(voice):
            return voice  # kokoro resolves the id internally via load_voice
        if voice in self._blend_cache:
            return self._blend_cache[voice]
        import torch
        components = parse_blend(voice)
        packs = [self._pipe.load_single_voice(name) for name, _ in components]
        weights = torch.tensor([w for _, w in components], dtype=packs[0].dtype)
        # packs: list of (N, ...) tensors -> weighted sum along a new stack dim.
        stacked = torch.stack(packs)                       # (K, ...)
        shape = [len(packs)] + [1] * (stacked.dim() - 1)
        blended = (stacked * weights.view(*shape)).sum(dim=0)
        self._blend_cache[voice] = blended
        return blended

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> Iterator[np.ndarray]:
        resolved = self._resolve_voice(voice)
        for _, _, audio in self._pipe(text, voice=resolved, speed=speed):
            yield to_numpy_24k(audio)
