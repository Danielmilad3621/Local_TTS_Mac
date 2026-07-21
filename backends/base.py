"""TTS backend interface and shared helpers.

A backend turns one chunk of text into mono float32 audio at 24 kHz. This module
intentionally does NOT import torch / kokoro / mlx so it stays cheap to import;
concrete backends pull their heavy deps lazily in their own modules.
"""

from __future__ import annotations

from typing import Iterator, Protocol, runtime_checkable

import numpy as np

SAMPLE_RATE = 24000  # Kokoro-82M native rate; the canonical rate for the whole pipeline.


class BackendUnavailable(RuntimeError):
    """Raised when a requested backend cannot be constructed (missing dep, wrong arch)."""


@runtime_checkable
class TTSBackend(Protocol):
    """Duck-typed contract every backend honors.

    `synthesize` yields one or more float32 mono numpy arrays at `sample_rate`
    (which MUST equal SAMPLE_RATE). Callers concatenate the yielded segments and
    insert their own silence between them.
    """

    name: str
    sample_rate: int

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> Iterator[np.ndarray]: ...

    def available_voices(self) -> dict[str, str]: ...

    def supports_blend(self) -> bool: ...


def to_numpy_24k(audio) -> np.ndarray:
    """Coerce a backend's audio (torch tensor / mlx array / list / ndarray) to
    a contiguous 1-D float32 numpy array. Mirrors the inline guard the original
    code used at tts_core.py:115 and batch.py."""
    if hasattr(audio, "detach"):          # torch.Tensor
        audio = audio.detach().cpu().numpy()
    elif hasattr(audio, "numpy"):         # tensors / some mlx wrappers
        try:
            audio = audio.numpy()
        except Exception:
            audio = np.asarray(audio)
    arr = np.asarray(audio, dtype=np.float32)
    return np.ascontiguousarray(arr.reshape(-1))


def parse_blend(spec: str) -> list[tuple[str, float]]:
    """Parse a voice spec into [(name, weight), ...] with weights summing to 1.0.

    "af_heart"                     -> [("af_heart", 1.0)]
    "af_heart:60,am_adam:40"       -> [("af_heart", 0.6), ("am_adam", 0.4)]
    "af_bella:0.7,af_sky:0.3"      -> [("af_bella", 0.7), ("af_sky", 0.3)]

    Missing weights are filled equally across the unweighted components; the
    final list is normalized so the weights sum to 1.0.
    """
    if not spec or not spec.strip():
        raise ValueError("Empty voice spec")

    parsed: list[tuple[str, float | None]] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        name, _, weight_str = token.partition(":")
        name = name.strip()
        if not name:
            raise ValueError(f"Invalid voice token: {token!r}")
        weight = float(weight_str) if weight_str.strip() else None
        parsed.append((name, weight))

    if not parsed:
        raise ValueError(f"No voices parsed from spec: {spec!r}")

    # Fill missing weights equally across the unweighted entries.
    given = [w for _, w in parsed if w is not None]
    remaining = max(0.0, 1.0 - sum(given)) if given else 1.0
    unweighted = [i for i, (_, w) in enumerate(parsed) if w is None]
    filled: list[tuple[str, float]] = []
    for i, (name, w) in enumerate(parsed):
        if w is None:
            w = (remaining / len(unweighted)) if unweighted else 0.0
        filled.append((name, float(w)))

    total = sum(w for _, w in filled)
    if total <= 0:
        raise ValueError(f"Voice blend weights sum to {total}: {spec!r}")
    return [(name, w / total) for name, w in filled]


def is_blend(spec: str) -> bool:
    """True if the spec names more than one voice (a weighted/equal blend)."""
    return len([t for t in spec.split(",") if t.strip()]) > 1
