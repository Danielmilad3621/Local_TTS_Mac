#!/bin/bash

# Required parameters:
# @raycast.schemaVersion 1
# @raycast.title Stop TTS
# @raycast.mode compact

# Optional parameters:
# @raycast.icon 🔇
# @raycast.packageName Local TTS

# Documentation:
# @raycast.description Stop the local Kokoro-FastAPI TTS service
# @raycast.author Daniel

if pkill -f "uvicorn api.src.main:app"; then
  echo "🛑 TTS stopped"
else
  echo "ℹ️ TTS was not running"
fi
