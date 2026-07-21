"""MLX-Audio Kokoro backend — the fast path on Apple Silicon.

Uses mlx-audio's Kokoro model (`mlx-community/Kokoro-82M-bf16` by default), which
generates native 24 kHz float32 audio. Benchmarks put this at tens of x real-time
on M-series. mlx-audio's public API drifts between releases, so all version-specific
calls are isolated here; failures raise BackendUnavailable so callers fall back to torch.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

from .base import SAMPLE_RATE, BackendUnavailable, to_numpy_24k

DEFAULT_MLX_MODEL = "mlx-community/Kokoro-82M-bf16"


class MLXKokoroBackend:
    name = "mlx"
    sample_rate = SAMPLE_RATE

    def __init__(self, lang_code: str = "a", repo_id: str | None = None):
        try:
            from mlx_audio.tts.utils import load_model
        except Exception as e:  # pragma: no cover - import guard
            raise BackendUnavailable(f"mlx-audio not importable: {e}") from e
        self.repo_id = repo_id or DEFAULT_MLX_MODEL
        self._lang = lang_code
        try:
            self._model = load_model(self.repo_id)
        except Exception as e:
            raise BackendUnavailable(f"failed to load MLX model {self.repo_id}: {e}") from e
        self._warmed = False
        self._fallback = None          # lazily-created TorchKokoroBackend
        self.fallback_count = 0        # chunks that fell back to torch
        self.ok_count = 0              # chunks synthesized on MLX

    def supports_blend(self) -> bool:
        # Weighted blends (name:weight) are handled by the torch backend; callers
        # route blend specs there. MLX serves single voices.
        return False

    def available_voices(self) -> dict[str, str]:
        try:
            from tts_core import VOICES_INFO
            return dict(VOICES_INFO)
        except Exception:
            return {}

    def warmup(self) -> None:
        """Run one tiny synth so the first real chunk isn't penalized by JIT/load."""
        if self._warmed:
            return
        try:
            for _ in self._model.generate(text="Ready.", voice="af_heart",
                                          speed=1.0, lang_code=self._lang):
                pass
        except Exception:
            pass
        self._warmed = True

    def _get_fallback(self):
        """Lazily build a torch backend used when MLX fails on a chunk.

        mlx-audio (0.4.x) has a length-dependent vocoder bug that crashes on a
        meaningful fraction of normal sentences; this keeps output correct.
        """
        if self._fallback is None:
            from .torch_kokoro import TorchKokoroBackend
            self._fallback = TorchKokoroBackend(lang_code=self._lang)
        return self._fallback

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> Iterator[np.ndarray]:
        # mlx-audio's Kokoro splits on '\n+' like the torch pipeline; our caller has
        # already collapsed single newlines inside paragraphs, so each call is one unit.
        try:
            results = list(self._model.generate(text=text, voice=voice, speed=speed,
                                                lang_code=self._lang))
        except Exception:
            # MLX vocoder bug on this chunk -> fall back to torch (slower but correct).
            self.fallback_count += 1
            yield from self._get_fallback().synthesize(text, voice, speed)
            return

        self.ok_count += 1
        for result in results:
            sr = getattr(result, "sample_rate", SAMPLE_RATE)
            audio = result.audio if hasattr(result, "audio") else result
            arr = to_numpy_24k(audio)
            if sr and sr != SAMPLE_RATE:
                arr = _resample(arr, sr, SAMPLE_RATE)
            yield arr


def _resample(arr: np.ndarray, src: int, dst: int) -> np.ndarray:
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(int(src), int(dst))
    return resample_poly(arr, dst // g, src // g).astype(np.float32)
