"""
TTS Core — Pure library for text-to-speech generation using Kokoro TTS.

No CLI, no print statements, no sys.exit. All I/O is handled by callers.
"""

import os
import re
import time
import numpy as np
import soundfile as sf


SAMPLE_RATE = 24000
PAUSE_BETWEEN_SENTENCES = 0.35   # seconds of silence between segments
PAUSE_BETWEEN_PARAGRAPHS = 0.8   # seconds of silence between paragraphs
PAUSE_BETWEEN_SECTIONS = 2.0     # seconds of silence between sections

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


def get_voices():
    """Return dict of voice_id -> description for all available voices."""
    return dict(VOICES_INFO)


def make_silence(duration_sec):
    """Generate a silent audio segment of the given duration."""
    return np.zeros(int(SAMPLE_RATE * duration_sec), dtype=np.float32)


def split_into_sections(text):
    """Split text by section markers (Chapter X, CHAPTER X, or --- separators)."""
    parts = re.split(r'\n(?=(?:Chapter|CHAPTER)\s+\d+|(?:Chapter|CHAPTER)\s+[IVXLC]+|---+)', text)
    sections = []
    for part in parts:
        stripped = part.strip()
        if stripped:
            sections.append(stripped)
    return sections if len(sections) > 1 else [text]


def split_into_paragraphs(text):
    """Split text into paragraphs by double newlines."""
    return [p.strip() for p in text.split('\n\n') if p.strip()]


def generate_audio(pipe, text, voice, speed, output_dir, output_format, file_stem, on_progress=None):
    """Generate audio from text using a pre-loaded Kokoro pipeline.

    Args:
        pipe: A loaded kokoro.KPipeline instance.
        text: The text to convert to speech.
        voice: Voice ID (e.g. "af_heart").
        speed: Speed multiplier (0.5-2.0).
        output_dir: Directory to write output files.
        output_format: "wav" or "mp3".
        file_stem: Base name for output files (no extension).
        on_progress: Optional callback(section, total_sections, paragraph, total_paragraphs).

    Returns:
        dict with keys:
            output_files: list of absolute paths to generated audio files
            total_duration_seconds: float
            output_dir: str
    """
    sections = split_into_sections(text)
    total_sections = len(sections)

    os.makedirs(output_dir, exist_ok=True)

    all_output_files = []
    total_duration = 0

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
            for _, _, audio in pipe(paragraph, voice=voice, speed=speed):
                para_segments.append(audio.numpy() if hasattr(audio, 'numpy') else np.array(audio))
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

        total_duration += sec_duration
        all_output_files.append(os.path.abspath(out_path))

    # Convert to MP3 if requested
    if output_format == "mp3":
        mp3_files = []
        for wav_path in all_output_files:
            mp3_path = wav_path.replace(".wav", ".mp3")
            os.system(f'ffmpeg -y -i "{wav_path}" -codec:a libmp3lame -qscale:a 2 "{mp3_path}" 2>/dev/null')
            if os.path.exists(mp3_path):
                mp3_files.append(mp3_path)
                os.remove(wav_path)
        all_output_files = mp3_files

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
            os.system(f'ffmpeg -y -i "{full_path}" -codec:a libmp3lame -qscale:a 2 "{mp3_full}" 2>/dev/null')
            if os.path.exists(mp3_full):
                os.remove(full_path)
                full_path = mp3_full

        all_output_files.append(os.path.abspath(full_path))

    return {
        "output_files": all_output_files,
        "total_duration_seconds": round(total_duration, 2),
        "output_dir": os.path.abspath(output_dir),
    }
