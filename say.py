#!/usr/bin/env python3
"""say.py — one-shot local TTS via the offline Kokoro-FastAPI server.

The service must be running (see SERVICE.md): ./start-service.sh

Usage:
  python say.py "Hello from my Mac."                 # speaks it (temp file, auto-play)
  python say.py "Save this." --out note.mp3          # write a file, no playback
  python say.py "Slower, British." --voice bf_emma --speed 0.85 --play
  echo "from a pipe" | python say.py -               # read text from stdin

Env:
  TTS_API    base URL of the service (default: http://127.0.0.1:8880)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

API = os.environ.get("TTS_API", "http://127.0.0.1:8880").rstrip("/")


def synth(text: str, voice: str, speed: float, fmt: str) -> bytes:
    """POST to the OpenAI-compatible /v1/audio/speech endpoint, return audio bytes."""
    payload = json.dumps({
        "model": "kokoro",
        "input": text,
        "voice": voice,
        "speed": speed,
        "response_format": fmt,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{API}/v1/audio/speech", data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.read()
    except urllib.error.URLError as e:
        sys.exit(
            f"Error: TTS request to {API} failed: {e.reason}\n"
            f"Is the service running?  ->  ./start-service.sh"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Speak text via the local TTS API.")
    ap.add_argument("text", help="Text to speak, or '-' to read from stdin")
    ap.add_argument("--voice", default=os.environ.get("TTS_VOICE", "af_heart"),
                    help="Voice id or 'a+b' blend (default: af_heart)")
    ap.add_argument("--speed", type=float, default=0.95, help="0.5-2.0 (default: 0.95)")
    ap.add_argument("--out", default=None, help="Output path (default: temp file, auto-played)")
    ap.add_argument("--format", default="mp3", choices=["mp3", "wav"], dest="fmt")
    ap.add_argument("--play", action="store_true", help="Play the result with afplay")
    args = ap.parse_args()

    text = sys.stdin.read() if args.text == "-" else args.text
    if not text.strip():
        sys.exit("Error: no text to speak.")

    audio = synth(text, args.voice, args.speed, args.fmt)

    out = args.out or tempfile.mkstemp(suffix=f".{args.fmt}")[1]
    with open(out, "wb") as f:
        f.write(audio)
    print(out)

    # Auto-play when writing to a temp file, or when --play is given.
    if args.play or not args.out:
        subprocess.run(["afplay", out], check=False)


if __name__ == "__main__":
    main()
