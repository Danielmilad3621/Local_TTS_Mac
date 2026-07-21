"""Translate the English note to Arabic (MSA + Egyptian colloquial) via local Ollama qwen3.

Fully offline. Writes ar_msa.txt and ar_egy.txt next to note.txt.
Numbers are requested as Arabic WORDS (every Arabic TTS mis-reads bare digits).
"""
from __future__ import annotations

import json
import pathlib
import sys
import urllib.request

HERE = pathlib.Path(__file__).parent
OLLAMA = "http://localhost:11434/api/generate"
MODEL = "qwen3:4b-instruct-2507-q4_K_M"

PROMPTS = {
    "msa": (
        "Translate the following English text into Modern Standard Arabic (الفصحى). "
        "Write all numbers as Arabic words, not digits. "
        "Keep it natural and fluent for being read aloud. "
        "Output ONLY the Arabic translation — no preamble, no notes, no transliteration, no English.\n\n"
        "English:\n{TEXT}\n\nArabic (MSA):"
    ),
    "egy": (
        "Translate the following English text into spoken EGYPTIAN colloquial Arabic (اللهجة المصرية العامية) "
        "as a native Cairene would actually say it — not Modern Standard Arabic. "
        "Write all numbers as Arabic words, not digits. "
        "Output ONLY the Egyptian Arabic translation — no preamble, no notes, no transliteration, no English.\n\n"
        "English:\n{TEXT}\n\nEgyptian Arabic:"
    ),
}


def gen(prompt: str) -> str:
    body = json.dumps({
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 1024},
    }).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["response"].strip()


def main() -> int:
    text = (HERE / "note.txt").read_text(encoding="utf-8").strip()
    for key, tmpl in PROMPTS.items():
        print(f"[translate] generating {key} ...", flush=True)
        out = gen(tmpl.replace("{TEXT}", text))
        dest = HERE / f"ar_{key}.txt"
        dest.write_text(out + "\n", encoding="utf-8")
        print(f"[translate] wrote {dest.name} ({len(out)} chars)\n{out}\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
