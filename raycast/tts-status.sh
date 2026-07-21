#!/bin/bash

# Required parameters:
# @raycast.schemaVersion 1
# @raycast.title TTS Status
# @raycast.mode compact

# Optional parameters:
# @raycast.icon 🔍
# @raycast.packageName Local TTS

# Documentation:
# @raycast.description Check whether the local TTS service is running
# @raycast.author Daniel

if curl -sf -o /dev/null --max-time 2 "http://127.0.0.1:8880/docs"; then
  PID="$(pgrep -f 'uvicorn api.src.main:app' | head -n1)"
  echo "✅ Running (PID ${PID:-?}) — http://127.0.0.1:8880"
else
  echo "🔴 Not running"
fi
