#!/bin/bash
# Start the local Kokoro-FastAPI TTS service (offline, loopback-only).
# Manual / on-demand alternative to the launchd LaunchAgent.
# Usage:  ./start-service.sh        (foreground; Ctrl-C to stop)
set -e

REPO="$HOME/Desktop/Dev/ai-generative/Kokoro-FastAPI"
cd "$REPO"

export USE_GPU=false
export USE_ONNX=false
export PYTHONPATH="$REPO:$REPO/api"
export MODEL_DIR=src/models
export VOICES_DIR=src/voices/v1_0
export WEB_PLAYER_PATH="$REPO/web"
export ESPEAK_DATA_PATH="$(brew --prefix espeak-ng)/share/espeak-ng-data"
export HF_HUB_OFFLINE=1            # fully offline once the model is cached

echo "Starting Kokoro-FastAPI on http://127.0.0.1:8880  (docs: /docs, web: /web)"
exec .venv/bin/uvicorn api.src.main:app --host 127.0.0.1 --port 8880
