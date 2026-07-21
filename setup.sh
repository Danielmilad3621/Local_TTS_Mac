#!/bin/bash
# Quick setup for macOS — run once on a new machine.
# Usage: ./setup.sh

set -e

echo "================================"
echo "  Local TTS for Mac — Setup"
echo "================================"
echo

# Check Python
if command -v python3.11 &>/dev/null; then
    PY_BIN=python3.11
elif command -v python3 &>/dev/null; then
    PY_BIN=python3
else
    echo "Python 3 not found. Install it with:"
    echo "  brew install python@3.11"
    exit 1
fi

PY_VERSION=$($PY_BIN -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "Python version: $PY_VERSION (using $PY_BIN)"

# Check ffmpeg (optional, for mp3 conversion)
if command -v ffmpeg &>/dev/null; then
    echo "ffmpeg: found"
else
    echo "ffmpeg: not found (optional — needed for mp3 output)"
    echo "  Install with: brew install ffmpeg"
fi

echo

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    $PY_BIN -m venv venv
else
    echo "Virtual environment already exists."
fi

# Activate and install
echo "Installing dependencies..."
source venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt -q

# Create output directory
mkdir -p output

echo
echo "================================"
echo "  Setup complete!"
echo "================================"
echo
echo "  Activate the environment:"
echo "    source venv/bin/activate"
echo
echo "  Quick test:"
echo "    python tts_generate.py sample.txt"
echo
echo "  List voices:"
echo "    python tts_generate.py --list-voices"
echo
echo "  Batch process a folder:"
echo "    python batch.py /path/to/text-files/"
echo
