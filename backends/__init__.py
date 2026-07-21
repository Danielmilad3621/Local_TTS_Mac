"""TTS backend factory.

`get_backend()` returns a backend honoring the TTSBackend contract. Selection:
  - "auto"  -> MLX if available (Apple Silicon + mlx-audio installed), else torch
  - "torch" -> PyTorch kokoro KPipeline (reference / fallback; supports weighted blends)
  - "mlx"   -> mlx-audio Kokoro-82M-bf16 (fast path; single voices)
  - "mlx-dia" / "mlx-csm" -> optional bigger models (Phase 4)

If a weighted/blended voice is requested for a backend that doesn't support it
(MLX), selection is downgraded to torch (which does support blends).
"""

from __future__ import annotations

import importlib.util
import platform

from .base import (
    SAMPLE_RATE,
    BackendUnavailable,
    TTSBackend,
    is_blend,
    parse_blend,
    to_numpy_24k,
)

__all__ = [
    "get_backend",
    "mlx_available",
    "BackendUnavailable",
    "TTSBackend",
    "SAMPLE_RATE",
    "is_blend",
    "parse_blend",
    "to_numpy_24k",
]


def mlx_available() -> bool:
    return (
        platform.machine() == "arm64"
        and importlib.util.find_spec("mlx_audio") is not None
    )


def get_backend(
    name: str = "auto",
    lang_code: str = "a",
    model: str | None = None,
    device: str | None = None,
    voice: str | None = None,
    *,
    ref_audio: str | None = None,
) -> TTSBackend:
    if name == "auto":
        name = "mlx" if mlx_available() else "torch"

    # MLX can't do weighted blends -> use torch when a blend voice is requested.
    if name == "mlx" and voice and is_blend(voice):
        name = "torch"

    # The bigger models are single-voice / cloning only; blends are a torch feature.
    if name in ("chatterbox", "qwen3") and voice and is_blend(voice):
        raise BackendUnavailable(f"{name} does not support voice blends; use --backend torch")

    if name == "torch":
        from .torch_kokoro import TorchKokoroBackend
        return TorchKokoroBackend(lang_code=lang_code, device=device)

    if name == "mlx":
        if not mlx_available():
            raise BackendUnavailable(
                "mlx-audio not available (need Apple Silicon + `pip install mlx-audio`)"
            )
        from .mlx_kokoro import MLXKokoroBackend
        return MLXKokoroBackend(lang_code=lang_code, repo_id=model)

    if name == "chatterbox":
        if not mlx_available():
            raise BackendUnavailable(
                "mlx-audio not available (need Apple Silicon + `pip install mlx-audio`)"
            )
        from .chatterbox import ChatterboxBackend
        return ChatterboxBackend(lang_code=lang_code, repo_id=model, ref_audio=ref_audio)

    if name in ("mlx-dia", "mlx-csm"):
        if not mlx_available():
            raise BackendUnavailable("mlx-audio not available for " + name)
        from .mlx_extra import MLXExtraBackend
        return MLXExtraBackend(engine=name, lang_code=lang_code, repo_id=model)

    raise BackendUnavailable(f"Unknown backend: {name!r}")
