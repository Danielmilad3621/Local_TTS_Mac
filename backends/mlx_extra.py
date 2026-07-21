"""Optional bigger MLX models for special content — Dia 1.6B and Sesame CSM-1B.

EXPERIMENTAL. These are heavier, more expressive models (good for dialogue /
character content), not for bulk audiobooks. They run via the same mlx-audio
toolchain as the Kokoro MLX backend but use their own conditioning schemes
(Dia: [S1]/[S2] dialogue tags; CSM: speaker context), so the Kokoro voice ids
and blend syntax do NOT apply. Output is resampled to 24 kHz so the rest of the
pipeline (silence/merge) stays valid. Set TTS_SEED for reproducible output.

Usage:
  python tts_generate.py script.txt --backend mlx-dia
  python tts_generate.py script.txt --backend mlx-csm --model mlx-community/csm-1b-8bit
"""

from __future__ import annotations

import os
from typing import Iterator

import numpy as np

from .base import SAMPLE_RATE, BackendUnavailable, to_numpy_24k
from .mlx_kokoro import _resample

DEFAULT_MODELS = {
    "mlx-dia": "mlx-community/Dia-1.6B",
    "mlx-csm": "mlx-community/csm-1b-8bit",
}


class MLXExtraBackend:
    sample_rate = SAMPLE_RATE

    def __init__(self, engine: str, lang_code: str = "a", repo_id: str | None = None):
        if engine not in DEFAULT_MODELS:
            raise BackendUnavailable(f"unknown extra engine: {engine}")
        self.name = engine
        self.repo_id = repo_id or DEFAULT_MODELS[engine]
        self._lang = lang_code
        try:
            from mlx_audio.tts.utils import load_model
            self._model = load_model(self.repo_id)
        except Exception as e:
            raise BackendUnavailable(
                f"failed to load {engine} model {self.repo_id}: {e}"
            ) from e
        self._seed = os.environ.get("TTS_SEED")

    def supports_blend(self) -> bool:
        return False

    def available_voices(self) -> dict[str, str]:
        return {}

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> Iterator[np.ndarray]:
        if self._seed is not None:
            try:
                import mlx.core as mx
                mx.random.seed(int(self._seed))
            except Exception:
                pass
        # Dia/CSM condition via the text/speaker scheme, not Kokoro voice ids; pass
        # the voice through only as a hint (models that ignore it are unaffected).
        kwargs = {"text": text, "speed": speed}
        try:
            results = self._model.generate(voice=voice, lang_code=self._lang, **kwargs)
        except TypeError:
            results = self._model.generate(**kwargs)

        for result in results:
            sr = getattr(result, "sample_rate", SAMPLE_RATE)
            audio = result.audio if hasattr(result, "audio") else result
            arr = to_numpy_24k(audio)
            if sr and sr != SAMPLE_RATE:
                arr = _resample(arr, sr, SAMPLE_RATE)
            yield arr
