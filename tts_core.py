"""
TTS Core — Pure library for text-to-speech generation.

No CLI, no print statements, no sys.exit. All I/O is handled by callers.
Synthesis is delegated to a pluggable backend (see the `backends/` package):
any object exposing `sample_rate` (== 24000) and
`synthesize(text, voice, speed) -> Iterator[np.ndarray]` (float32 mono @ 24 kHz).
For backward compatibility, a raw kokoro KPipeline may still be passed as `pipe=`.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
import soundfile as sf


SAMPLE_RATE = 24000
PAUSE_BETWEEN_SENTENCES = 0.35   # seconds of silence between segments
PAUSE_BETWEEN_PARAGRAPHS = 0.8   # seconds of silence between paragraphs
PAUSE_BETWEEN_SECTIONS = 2.0     # seconds of silence between sections

DEFAULT_MAX_CHUNK_CHARS = 500    # paragraphs longer than this are sentence-split

VOICES_INFO = {
    "af_heart": "American Female - Heart (warm, expressive)",
    "af_alloy": "American Female - Alloy",
    "af_aoede": "American Female - Aoede",
    "af_bella": "American Female - Bella",
    "af_jessica": "American Female - Jessica",
    "af_kore": "American Female - Kore",
    "af_nicole": "American Female - Nicole",
    "af_nova": "American Female - Nova",
    "af_river": "American Female - River",
    "af_sarah": "American Female - Sarah",
    "af_sky": "American Female - Sky",
    "am_adam": "American Male - Adam",
    "am_echo": "American Male - Echo",
    "am_eric": "American Male - Eric",
    "am_liam": "American Male - Liam",
    "am_michael": "American Male - Michael",
    "am_onyx": "American Male - Onyx",
    "bf_emma": "British Female - Emma",
    "bf_isabella": "British Female - Isabella",
    "bf_alice": "British Female - Alice",
    "bf_lily": "British Female - Lily",
    "bm_daniel": "British Male - Daniel",
    "bm_fable": "British Male - Fable",
    "bm_george": "British Male - George",
    "bm_lewis": "British Male - Lewis",
}


@dataclass(frozen=True)
class PostProcess:
    """Audio post-processing options."""
    normalize: bool = False
    target_lufs: float = -16.0
    true_peak: float = -1.0


def get_voices() -> dict[str, str]:
    """Return dict of voice_id -> description for all available voices."""
    return dict(VOICES_INFO)


def make_silence(duration_sec: float) -> np.ndarray:
    """Generate a silent audio segment of the given duration."""
    return np.zeros(int(SAMPLE_RATE * duration_sec), dtype=np.float32)


# --------------------------------------------------------------------------- #
# Text preprocessing
# --------------------------------------------------------------------------- #

_FRONTMATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)       # YAML frontmatter at file start
_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)               # fenced code blocks -> drop
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")                    # images -> drop
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")                    # [text](url) -> text
_INLINE_CODE = re.compile(r"`([^`]+)`")                         # `x` -> x
_HEADING = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+", re.MULTILINE)  # leading # of headings -> ''
_BLOCKQUOTE = re.compile(r"^[ \t]{0,3}>[ \t]?", re.MULTILINE)   # leading > -> ''
_LIST_BULLET = re.compile(r"^[ \t]*[-*+][ \t]+", re.MULTILINE)  # "- item" -> "item"
_LIST_NUM = re.compile(r"^[ \t]*\d+\.[ \t]+", re.MULTILINE)     # "1. item" -> "item"
_EMPH = re.compile(r"(\*\*|__|\*|_)(.+?)\1")                    # **b**/_i_ -> inner text


def clean_markdown(text: str) -> str:
    """Strip markdown so the synth speaks prose, not syntax.

    Removes frontmatter, code, images, link URLs (keeping labels), headings,
    blockquote/list markers and emphasis. Crucially it COLLAPSES single newlines
    inside a paragraph into spaces (paragraphs stay separated by blank lines) —
    without this, a sentence wrapped across a single newline gets cut mid-sentence.
    Standalone `---` separators are preserved so section splitting still works.
    """
    text = _FRONTMATTER.sub("", text)
    text = _CODE_FENCE.sub("", text)
    text = _IMAGE.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = _INLINE_CODE.sub(r"\1", text)
    text = _HEADING.sub("", text)
    text = _BLOCKQUOTE.sub("", text)
    text = _LIST_BULLET.sub("", text)
    text = _LIST_NUM.sub("", text)
    text = _EMPH.sub(r"\2", text)

    # Collapse single newlines within each paragraph to spaces; keep paragraph breaks.
    paragraphs = re.split(r"\n[ \t]*\n+", text)
    cleaned = []
    for para in paragraphs:
        stripped = para.strip()
        if not stripped:
            continue
        # A lone separator line stays on its own so section splitting sees it.
        if re.fullmatch(r"-{3,}", stripped):
            cleaned.append(stripped)
        else:
            cleaned.append(re.sub(r"[ \t]*\n[ \t]*", " ", stripped))
    return "\n\n".join(cleaned).strip()


def split_into_sections(text: str) -> list[str]:
    """Split text by section markers (Chapter X, CHAPTER X, or --- separators)."""
    parts = re.split(r'\n(?=(?:Chapter|CHAPTER)\s+\d+|(?:Chapter|CHAPTER)\s+[IVXLC]+|---+)', text)
    sections = []
    for part in parts:
        stripped = part.strip()
        if stripped and not re.fullmatch(r"-{3,}", stripped):
            sections.append(stripped)
    return sections if len(sections) > 1 else [text]


def split_into_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs by double newlines."""
    return [p.strip() for p in text.split('\n\n') if p.strip()]


# Sentence boundary: end punctuation + optional closing quote/bracket + whitespace,
# followed by a capital/digit/opening quote. Abbreviations are masked first.
_SENT_BOUNDARY = re.compile(r'(?<=[.!?])["\')\]]?\s+(?=[A-Z0-9"\'(])')
_PROTECT = re.compile(
    r'\b(?:[A-Z]\.){2,}|\b\w+\.\w+|\d+\.\d+|\.\.\.|'
    r'(?:e\.g|i\.e|etc|vs|Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|No|Inc|Ltd|Co)\.',
    re.IGNORECASE,
)


def split_long_paragraph(paragraph: str, max_chars: int = DEFAULT_MAX_CHUNK_CHARS) -> list[str]:
    """Split a paragraph into chunks <= ~max_chars at sentence boundaries.

    Short paragraphs pass through unchanged. Protects decimals, initialisms and
    common abbreviations from being treated as sentence ends.
    """
    if len(paragraph) <= max_chars:
        return [paragraph]

    # Mask protected tokens so we don't split inside them.
    protected: list[str] = []

    def _mask(m: re.Match) -> str:
        protected.append(m.group(0))
        return f"\x00{len(protected) - 1}\x00"

    masked = _PROTECT.sub(_mask, paragraph)
    sentences = _SENT_BOUNDARY.split(masked)

    def _unmask(s: str) -> str:
        return re.sub(r"\x00(\d+)\x00", lambda m: protected[int(m.group(1))], s)

    chunks: list[str] = []
    current = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) > max_chars and current:
            chunks.append(_unmask(current))
            current = sent
        else:
            current = candidate
    if current:
        chunks.append(_unmask(current))

    # Hard fallback: word-wrap any chunk that is still over the limit (e.g. a
    # single run-on "sentence"), so no chunk ever exceeds Kokoro's token budget.
    bounded: list[str] = []
    for chunk in chunks:
        if len(chunk) <= max_chars:
            bounded.append(chunk)
            continue
        words, line = chunk.split(), ""
        for w in words:
            cand = f"{line} {w}".strip()
            if len(cand) > max_chars and line:
                bounded.append(line)
                line = w
            else:
                line = cand
        if line:
            bounded.append(line)
    return bounded or [paragraph]


# --------------------------------------------------------------------------- #
# ffmpeg helpers (loudness normalization + mp3 encoding)
# --------------------------------------------------------------------------- #

_FFMPEG_OK: bool | None = None


def ffmpeg_available() -> bool:
    """True if a working ffmpeg is on PATH (cached). Detects the dyld-broken case."""
    global _FFMPEG_OK
    if _FFMPEG_OK is None:
        exe = shutil.which("ffmpeg")
        if not exe:
            _FFMPEG_OK = False
        else:
            try:
                r = subprocess.run([exe, "-version"], capture_output=True, timeout=15)
                _FFMPEG_OK = r.returncode == 0
            except Exception:
                _FFMPEG_OK = False
    return _FFMPEG_OK


def normalize_wav(path: str, target_lufs: float = -16.0, true_peak: float = -1.0) -> bool:
    """Loudness-normalize a WAV in place (EBU R128 loudnorm). Returns success."""
    if not ffmpeg_available():
        return False
    fd, tmp = tempfile.mkstemp(suffix=".wav", dir=os.path.dirname(path) or ".")
    os.close(fd)
    af = f"loudnorm=I={target_lufs}:TP={true_peak}:LRA=11"
    try:
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", path, "-af", af, "-ar", str(SAMPLE_RATE),
             "-c:a", "pcm_s16le", tmp],
            capture_output=True, timeout=600,
        )
        if r.returncode == 0 and os.path.getsize(tmp) > 0:
            os.replace(tmp, path)
            os.chmod(path, 0o644)  # mkstemp creates 0600; restore normal perms
            return True
        return False
    except Exception:
        return False
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def wav_to_mp3(wav_path: str, mp3_path: str, remove_wav: bool = True) -> bool:
    """Encode a WAV to MP3 via ffmpeg (libmp3lame). Returns success."""
    if not ffmpeg_available():
        return False
    try:
        r = subprocess.run(
            ["ffmpeg", "-y", "-i", wav_path, "-codec:a", "libmp3lame",
             "-qscale:a", "2", mp3_path],
            capture_output=True, timeout=600,
        )
        if r.returncode == 0 and os.path.exists(mp3_path):
            if remove_wav and os.path.exists(wav_path):
                os.remove(wav_path)
            return True
        return False
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Legacy adapter
# --------------------------------------------------------------------------- #

class _LegacyPipeBackend:
    """Adapts a raw kokoro KPipeline to the backend contract (back-compat)."""
    name = "torch-legacy"
    sample_rate = SAMPLE_RATE

    def __init__(self, pipe):
        self._pipe = pipe

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> Iterator[np.ndarray]:
        for _, _, audio in self._pipe(text, voice=voice, speed=speed):
            yield audio.numpy() if hasattr(audio, "numpy") else np.asarray(audio, dtype=np.float32)


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #

def generate_audio(
    backend=None,
    text: str = "",
    voice: str = "af_heart",
    speed: float = 1.0,
    output_dir: str = ".",
    output_format: str = "wav",
    file_stem: str = "output",
    on_progress: Callable[[int, int, int, int], None] | None = None,
    *,
    pipe=None,
    clean: bool = True,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    post_process: PostProcess | None = None,
) -> dict:
    """Generate audio from text using a TTS backend.

    Args:
        backend: object with `sample_rate` and `synthesize(text, voice, speed)`.
        text: the text (or markdown) to convert.
        voice: voice id (e.g. "af_heart") or blend spec ("af_heart:60,am_adam:40").
        speed: speed multiplier (0.5-2.0).
        output_dir: directory to write output files.
        output_format: "wav" or "mp3".
        file_stem: base name for output files (no extension).
        on_progress: optional callback(section, total_sections, paragraph, total_paragraphs).
        pipe: DEPRECATED — a raw kokoro KPipeline, wrapped as a backend.
        clean: strip markdown before synthesis.
        max_chunk_chars: sentence-split paragraphs longer than this.
        post_process: PostProcess options (loudness normalization).

    Returns:
        dict with output_files, total_duration_seconds, output_dir.
    """
    if backend is None:
        if pipe is not None:
            backend = _LegacyPipeBackend(pipe)
        else:
            raise ValueError("generate_audio requires a `backend` (or legacy `pipe`)")

    if getattr(backend, "sample_rate", SAMPLE_RATE) != SAMPLE_RATE:
        raise ValueError(
            f"backend sample_rate {backend.sample_rate} != expected {SAMPLE_RATE}"
        )

    post_process = post_process or PostProcess()

    if clean:
        text = clean_markdown(text)

    sections = split_into_sections(text)
    total_sections = len(sections)

    os.makedirs(output_dir, exist_ok=True)

    all_output_files = []
    total_duration = 0.0

    for sec_idx, section_text in enumerate(sections):
        sec_num = sec_idx + 1
        paragraphs = split_into_paragraphs(section_text)
        audio_segments = []

        for p_idx, paragraph in enumerate(paragraphs):
            if not paragraph.strip():
                continue

            if on_progress:
                on_progress(sec_num, total_sections, p_idx + 1, len(paragraphs))

            para_segments = []
            for chunk in split_long_paragraph(paragraph, max_chunk_chars):
                for audio in backend.synthesize(chunk, voice=voice, speed=speed):
                    para_segments.append(audio)
                    para_segments.append(make_silence(PAUSE_BETWEEN_SENTENCES))

            if para_segments:
                para_segments[-1] = make_silence(PAUSE_BETWEEN_PARAGRAPHS)
                audio_segments.extend(para_segments)

        if not audio_segments:
            continue

        section_audio = np.concatenate(audio_segments)
        sec_duration = len(section_audio) / SAMPLE_RATE

        if total_sections == 1:
            out_filename = f"{file_stem}.wav"
        else:
            out_filename = f"{file_stem}_part{sec_num:02d}.wav"

        out_path = os.path.join(output_dir, out_filename)
        sf.write(out_path, section_audio, SAMPLE_RATE)

        if post_process.normalize:
            normalize_wav(out_path, post_process.target_lufs, post_process.true_peak)

        total_duration += sec_duration
        all_output_files.append(os.path.abspath(out_path))

    # Convert to MP3 if requested
    if output_format == "mp3":
        mp3_files = []
        for wav_path in all_output_files:
            mp3_path = wav_path.replace(".wav", ".mp3")
            if wav_to_mp3(wav_path, mp3_path):
                mp3_files.append(mp3_path)
        all_output_files = mp3_files or all_output_files

    # Merge into a single file if multiple sections
    if total_sections > 1 and all_output_files:
        full_audio = []
        for f_path in all_output_files:
            data, _ = sf.read(f_path)
            full_audio.append(data)
            full_audio.append(make_silence(PAUSE_BETWEEN_SECTIONS))

        full_path = os.path.join(output_dir, f"{file_stem}_full.wav")
        sf.write(full_path, np.concatenate(full_audio), SAMPLE_RATE)

        if output_format == "mp3":
            mp3_full = full_path.replace(".wav", ".mp3")
            if wav_to_mp3(full_path, mp3_full):
                full_path = mp3_full

        all_output_files.append(os.path.abspath(full_path))

    return {
        "output_files": all_output_files,
        "total_duration_seconds": round(total_duration, 2),
        "output_dir": os.path.abspath(output_dir),
        "backend": getattr(backend, "name", "unknown"),
    }
