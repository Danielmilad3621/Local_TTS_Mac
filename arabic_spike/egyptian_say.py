#!/usr/bin/env python3
"""egyptian_say.py — local Egyptian-Arabic text-to-speech via Habibi-TTS (offline, on this Mac).

Pipeline:  English text --(qwen3 / Ollama, local)--> Egyptian Arabic --> Habibi-TTS (EGY) --> audio
Arabic input is spoken directly (translation skipped). The translator keeps proper nouns
(people / cities / companies) in English spelling. NOTE: Habibi is brilliant at Arabic but
still pronounces embedded English names roughly — that's a known limitation of the offline route.

Run it with the MAIN venv's python (it has num2words/soundfile); it shells out to the
isolated venv-habibi for synthesis, so the two torch stacks never collide.

Examples:
  ../venv/bin/python egyptian_say.py "I'm flying to Dublin tomorrow to meet Daniel." --play
  ../venv/bin/python egyptian_say.py --file note.txt --out ~/Desktop/note.mp3 --play
  ../venv/bin/python egyptian_say.py "أنا رايح دبلن بكرة" --play          # already Arabic
  ../venv/bin/python egyptian_say.py "..." --ref my_voice.wav --ref-text "..."   # your own voice
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import urllib.request

HERE = pathlib.Path(__file__).parent
HABIBI = HERE / "venv-habibi" / "bin" / "habibi-tts_infer-cli"
REF_WAV = HERE / "ref_salma.wav"
REF_TXT = HERE / "ref_text.txt"
OUT_DIR = HERE.parent / "output" / "arabic_spike"
OLLAMA = "http://localhost:11434/api/generate"
MODEL = "qwen3:4b-instruct-2507-q4_K_M"


def is_arabic(text: str) -> bool:
    return bool(re.search(r"[؀-ۿ]", text))


def translate(text: str, dialect: str) -> str:
    if dialect == "MSA":
        style = "Modern Standard Arabic (الفصحى) — clear and natural for reading aloud"
        tail = "Arabic (MSA):"
    else:
        style = ("spoken EGYPTIAN colloquial Arabic (اللهجة المصرية) the way a Cairene "
                 "would actually say it")
        tail = "Egyptian Arabic:"
    prompt = (
        f"Translate the following English text into {style}. Keep proper nouns "
        "(names of people, cities, companies, brands) in their ORIGINAL English/Latin "
        "spelling. Write numbers as Arabic words. Output ONLY the Arabic translation, "
        f"nothing else.\n\nEnglish:\n{text}\n\n{tail}"
    )
    body = json.dumps(
        {"model": MODEL, "prompt": prompt, "stream": False, "options": {"temperature": 0.3}}
    ).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["response"].strip()


def normalize_numbers(text: str) -> str:
    """Convert any stray digits to Arabic words (Habibi mis-reads bare digits)."""
    try:
        from num2words import num2words
    except ImportError:
        return text
    text = text.translate({ord("٠") + i: str(i) for i in range(10)})  # Arabic-Indic -> ascii
    return re.sub(r"\d+", lambda m: num2words(int(m.group()), lang="ar"), text)


def synth(arabic_text: str, out_wav: pathlib.Path, ref_wav: str, ref_text: str,
          device: str, nfe: int, dialect: str = "EGY") -> None:
    cmd = [
        str(HABIBI), "-m", "Specialized", "-d", dialect,
        "-r", ref_wav, "-t", arabic_text,
        "-o", str(out_wav.parent), "-w", out_wav.name,
        "--device", device, "--nfe_step", str(nfe), "--remove_silence",
    ]
    if ref_text:  # omit -s entirely when unknown -> Habibi auto-transcribes the reference
        cmd[cmd.index("-r") + 2:cmd.index("-r") + 2] = ["-s", ref_text]
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Local Egyptian-Arabic TTS via Habibi.")
    ap.add_argument("text", nargs="?", help="text to speak (English or Arabic)")
    ap.add_argument("--file", help="read text from a file instead")
    ap.add_argument("--no-translate", action="store_true", help="treat input as Arabic, skip translation")
    ap.add_argument("--dialect", choices=["EGY", "MSA"], default="EGY",
                    help="EGY=Egyptian colloquial (default), MSA=Modern Standard Arabic (الفصحى)")
    ap.add_argument("--ref", default=str(REF_WAV), help="reference voice WAV (default: clean Egyptian 'Salma')")
    ap.add_argument("--ref-text", default=None, help="exact transcript of the reference WAV")
    ap.add_argument("--out", default=None, help="output path (.wav or .mp3)")
    ap.add_argument("--play", action="store_true", help="play the result with afplay")
    ap.add_argument("--device", default="mps", help="mps (default) or cpu")
    ap.add_argument("--nfe", type=int, default=32, help="quality steps (higher=better/slower)")
    args = ap.parse_args()

    text = (pathlib.Path(args.file).read_text(encoding="utf-8").strip()
            if args.file else (args.text or "")).strip()
    if not text:
        ap.error("provide text or --file")

    if args.no_translate or is_arabic(text):
        arabic = text
        print("[say] input is Arabic — speaking directly (no translation).")
    else:
        label = "MSA (الفصحى)" if args.dialect == "MSA" else "Egyptian Arabic"
        print(f"[say] translating English → {label} via qwen3 (local) …")
        arabic = translate(text, args.dialect)
    arabic = normalize_numbers(arabic)
    print(f"[say] Arabic text:\n{arabic}\n")

    if args.ref_text:
        ref_text = args.ref_text
    elif os.path.abspath(args.ref) == os.path.abspath(str(REF_WAV)) and REF_TXT.exists():
        ref_text = REF_TXT.read_text(encoding="utf-8").strip()
    else:
        ref_text = ""
        print("[say] note: custom --ref without --ref-text → Habibi will auto-transcribe it.", file=sys.stderr)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_wav = OUT_DIR / "say_egyptian.wav"
    print(f"[say] synthesizing with Habibi ({args.dialect}, device={args.device}) …")
    synth(arabic, out_wav, args.ref, ref_text, args.device, args.nfe, args.dialect)

    final = out_wav
    if args.out:
        dest = pathlib.Path(args.out).expanduser()
        if dest.suffix.lower() == ".mp3":
            subprocess.run(["ffmpeg", "-y", "-i", str(out_wav), "-codec:a", "libmp3lame",
                            "-qscale:a", "2", str(dest)], capture_output=True, check=False)
        else:
            subprocess.run(["cp", str(out_wav), str(dest)], check=False)
        final = dest
    print(f"[say] ✅ wrote {final}")

    if args.play:
        subprocess.run(["afplay", str(final)], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
