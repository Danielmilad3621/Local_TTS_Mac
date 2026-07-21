"""Chatterbox Turbo backend — the more-human model on Apple Silicon.

Chatterbox (Resemble AI, MIT) is markedly more natural/expressive than Kokoro and
runs fully offline via mlx-audio. It is a *cloning* model: with no reference it uses
its built-in default voice; given a ~10s reference WAV (``ref_audio`` / ``TTS_REF_AUDIO``)
it speaks in that cloned voice. Native sample rate is 24 kHz, so no resampling is
normally needed (we still honour ``result.sample_rate`` defensively).

Unlike the MLX-Kokoro backend, there is **no torch fallback** here: Kokoro can't
reproduce a cloned voice, so a silent swap would change the speaker mid-file. On a
hard failure we raise so the caller sees it.

Tuning (long-form stability) defaults to temperature=0.5, repetition_penalty=1.5,
overridable via TTS_CB_TEMPERATURE / TTS_CB_REP_PENALTY / TTS_CB_EXAGGERATION.
"""

from __future__ import annotations

import os
from typing import Iterator

import numpy as np

from .base import SAMPLE_RATE, BackendUnavailable, to_numpy_24k
from .mlx_kokoro import _resample

DEFAULT_CHATTERBOX_MODEL = "mlx-community/Chatterbox-Turbo-TTS-fp16"


def _envf(name: str, default: float) -> float:
    v = os.environ.get(name)
    try:
        return float(v) if v not in (None, "") else default
    except ValueError:
        return default


class ChatterboxBackend:
    name = "chatterbox"
    sample_rate = SAMPLE_RATE

    def __init__(self, lang_code: str = "a", repo_id: str | None = None,
                 ref_audio: str | None = None):
        try:
            from mlx_audio.tts.utils import load_model
        except Exception as e:  # pragma: no cover - import guard
            raise BackendUnavailable(f"mlx-audio not importable: {e}") from e

        self.repo_id = repo_id or DEFAULT_CHATTERBOX_MODEL
        self._lang = "en"  # Chatterbox uses ISO codes, not Kokoro's "a"/"b"

        # Optional voice cloning reference (path checked up front, fail loud).
        self._ref = ref_audio or os.environ.get("TTS_REF_AUDIO") or None
        if self._ref:
            self._ref = os.path.expanduser(self._ref)
            if not os.path.isfile(self._ref):
                raise BackendUnavailable(
                    f"--ref-audio / TTS_REF_AUDIO not found: {self._ref}"
                )

        self._temperature = _envf("TTS_CB_TEMPERATURE", 0.5)
        self._rep_penalty = _envf("TTS_CB_REP_PENALTY", 1.5)
        # exaggeration/CFG are ignored by the Turbo model; only pass it when the user
        # explicitly opts in (e.g. running the non-Turbo base model), to avoid noisy warnings.
        env_exag = os.environ.get("TTS_CB_EXAGGERATION")
        self._exaggeration = float(env_exag) if env_exag not in (None, "") else None

        try:
            self._model = load_model(self.repo_id)
        except Exception as e:
            raise BackendUnavailable(
                f"failed to load Chatterbox model {self.repo_id}: {e}"
            ) from e

        self._warmed = False
        self.ok_count = 0
        self.fallback_count = 0  # parity with mlx_kokoro stats (unused here)

    def supports_blend(self) -> bool:
        return False

    def available_voices(self) -> dict[str, str]:
        if self._ref:
            return {"clone": f"Cloned from {os.path.basename(self._ref)}"}
        return {}

    def warmup(self) -> None:
        if self._warmed:
            return
        try:
            for _ in self.synthesize("Ready.", voice="", speed=1.0):
                pass
        except Exception:
            pass
        self._warmed = True

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> Iterator[np.ndarray]:
        kwargs = dict(
            text=text, speed=speed, lang_code=self._lang,
            temperature=self._temperature, repetition_penalty=self._rep_penalty,
            ref_audio=self._ref, verbose=False,
        )
        if self._exaggeration is not None:
            kwargs["exaggeration"] = self._exaggeration
        try:
            results = list(self._model.generate(**kwargs))
        except TypeError:
            # mlx-audio API drift: retry with the minimal, stable kwarg set.
            results = list(self._model.generate(text=text, speed=speed, ref_audio=self._ref))

        self.ok_count += 1
        for result in results:
            sr = getattr(result, "sample_rate", SAMPLE_RATE)
            audio = result.audio if hasattr(result, "audio") else result
            arr = to_numpy_24k(audio)
            if sr and sr != SAMPLE_RATE:
                arr = _resample(arr, sr, SAMPLE_RATE)
            yield arr
