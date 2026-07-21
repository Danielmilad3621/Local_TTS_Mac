"""
TTS MCP Server — Expose local Kokoro TTS as tools for Claude Code.

Provides three tools:
  - list_voices: Show all available voices
  - tts_from_text: Convert inline text to audio
  - tts_from_file: Convert a text file to audio

The Kokoro model is loaded lazily on first use and cached in memory.
"""

import os
import time
from pathlib import Path

from mcp.server.fastmcp import FastMCP

import tts_core
from backends import get_backend, is_blend, parse_blend

PROJECT_DIR = Path(__file__).parent.resolve()
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output"

mcp = FastMCP(
    "tts",
    instructions=(
        "Local text-to-speech using Kokoro TTS. "
        "Converts text or text files into WAV/MP3 audio files. "
        "No API keys needed — runs entirely on-device. "
        "24 voices available across American/British, Male/Female."
    ),
)

# Cache backends so the model isn't reloaded on every call.
_backends = {}


def _get_backend(voice: str, backend: str = "auto", model: str | None = None):
    """Get or create a backend for the given voice's language."""
    lang_code = "a" if voice.startswith("a") else "b"
    key = (backend, lang_code, model, is_blend(voice))
    if key not in _backends:
        _backends[key] = get_backend(backend, lang_code=lang_code, model=model, voice=voice)
    return _backends[key]


def _validate_voice(voice: str):
    for name, _ in parse_blend(voice):
        if name not in tts_core.VOICES_INFO:
            valid = ", ".join(sorted(tts_core.VOICES_INFO.keys()))
            raise ValueError(f"Unknown voice '{name}'. Valid voices: {valid}")


def _validate_speed(speed: float):
    if not (0.5 <= speed <= 2.0):
        raise ValueError(f"Speed must be between 0.5 and 2.0, got {speed}")


@mcp.tool()
def list_voices() -> dict:
    """List all available Kokoro TTS voices with their descriptions.

    Returns a dict mapping voice IDs to descriptions.
    Voice ID prefixes indicate style: af_=American Female, am_=American Male,
    bf_=British Female, bm_=British Male.
    """
    return tts_core.get_voices()


@mcp.tool()
def tts_from_text(
    text: str,
    voice: str = "af_heart",
    speed: float = 0.95,
    output_format: str = "wav",
    output_path: str | None = None,
    name: str = "output",
    backend: str = "auto",
    model: str | None = None,
    normalize: bool = False,
) -> dict:
    """Convert text to an audio file using Kokoro TTS.

    Args:
        text: The text to convert to speech.
        voice: Voice ID (default: af_heart). Use list_voices to see all options.
        speed: Speed multiplier, 0.5 (slow) to 2.0 (fast). Default: 0.95.
        output_format: "wav" or "mp3" (mp3 requires ffmpeg).
        output_path: Full path for the output file. If not provided, auto-generates
                     in the tts project output directory.
        name: Base name for the output file when output_path is not given.

    Returns:
        dict with output_path, duration_seconds, voice, and format.
    """
    _validate_voice(voice)
    _validate_speed(speed)

    if output_path:
        out_dir = str(Path(output_path).parent)
        file_stem = Path(output_path).stem
    else:
        timestamp = int(time.time())
        file_stem = f"{name}_{timestamp}"
        out_dir = str(DEFAULT_OUTPUT_DIR)

    backend_obj = _get_backend(voice, backend=backend, model=model)
    result = tts_core.generate_audio(
        backend=backend_obj,
        text=text,
        voice=voice,
        speed=speed,
        output_dir=out_dir,
        output_format=output_format,
        file_stem=file_stem,
        post_process=tts_core.PostProcess(normalize=normalize),
    )

    return {
        "output_path": result["output_files"][0] if result["output_files"] else None,
        "all_files": result["output_files"],
        "duration_seconds": result["total_duration_seconds"],
        "voice": voice,
        "format": output_format,
        "backend": result["backend"],
    }


@mcp.tool()
def tts_from_file(
    input_path: str,
    voice: str = "af_heart",
    speed: float = 0.95,
    output_format: str = "wav",
    output_dir: str | None = None,
    backend: str = "auto",
    model: str | None = None,
    normalize: bool = False,
) -> dict:
    """Convert a text file to audio using Kokoro TTS.

    Supports chapter/section splitting: files with "Chapter X" headers or "---"
    separators produce one audio file per section plus a merged full file.

    Args:
        input_path: Absolute path to the input .txt file.
        voice: Voice ID (default: af_heart). Use list_voices to see all options.
        speed: Speed multiplier, 0.5 (slow) to 2.0 (fast). Default: 0.95.
        output_format: "wav" or "mp3" (mp3 requires ffmpeg).
        output_dir: Directory for output files. If not provided, auto-generates
                    in the tts project output directory.

    Returns:
        dict with output_files, total_duration_seconds, and output_dir.
    """
    _validate_voice(voice)
    _validate_speed(speed)

    input_file = Path(input_path)
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    text = input_file.read_text(encoding="utf-8")
    file_stem = input_file.stem

    if not output_dir:
        output_dir = str(DEFAULT_OUTPUT_DIR / f"tts_{file_stem}")

    backend_obj = _get_backend(voice, backend=backend, model=model)
    result = tts_core.generate_audio(
        backend=backend_obj,
        text=text,
        voice=voice,
        speed=speed,
        output_dir=output_dir,
        output_format=output_format,
        file_stem=file_stem,
        post_process=tts_core.PostProcess(normalize=normalize),
    )

    return {
        "output_files": result["output_files"],
        "total_duration_seconds": result["total_duration_seconds"],
        "output_dir": result["output_dir"],
        "voice": voice,
        "format": output_format,
        "backend": result["backend"],
    }


if __name__ == "__main__":
    mcp.run()
