#!/bin/bash

# Required parameters:
# @raycast.schemaVersion 1
# @raycast.title Start TTS
# @raycast.mode compact

# Optional parameters:
# @raycast.icon 🔊
# @raycast.packageName Local TTS

# Documentation:
# @raycast.description Start the local Kokoro-FastAPI TTS service on 127.0.0.1:8880
# @raycast.author Daniel

START="$HOME/Desktop/Dev/ai-generative/Local_TTS_Mac/start-service.sh"
HEALTH="http://127.0.0.1:8880/docs"
LOG="/tmp/kokoro.log"

# Already up? (idempotent — safe to hit twice)
if curl -sf -o /dev/null --max-time 2 "$HEALTH"; then
  echo "✅ TTS already running — http://127.0.0.1:8880"
  exit 0
fi

# Launch detached so it survives Raycast finishing the command
nohup "$START" >"$LOG" 2>&1 &
disown

# Wait for the CPU model to load (a few seconds), then confirm
for _ in $(seq 1 15); do
  sleep 1
  if curl -sf -o /dev/null --max-time 2 "$HEALTH"; then
    echo "✅ TTS started — http://127.0.0.1:8880"
    exit 0
  fi
done

echo "⏳ Launched, still warming up — run 'TTS Status' or check $LOG"
exit 0
