# Local TTS API service (offline, loopback-only)

An always-on, OpenAI-compatible TTS endpoint for other projects **on this Mac**, using
[Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI) run natively (no Docker).
It binds `127.0.0.1:8880` only — reachable solely from this machine, no network exposure,
and runs fully offline after the one-time model download.

> Two lanes share the Kokoro voices: this **API** (PyTorch CPU) for ad-hoc calls from other
> projects, and the **CLI** (`tts_generate.py --backend mlx`) for fast long-form batches.
> The API stays Kokoro-only; bigger models (Dia/CSM) live in the CLI MLX lane.

## Install (one-time)

```bash
brew install espeak-ng                     # phonemizer dep (already installed here)
cd ~/Desktop/Dev/ai-generative
git clone https://github.com/remsky/Kokoro-FastAPI.git
cd Kokoro-FastAPI
uv venv --python 3.11
uv pip install -e ".[cpu]"                 # CPU build (safe on arm64; CUDA extra fails)
uv run --no-sync python docker/scripts/download_model.py --output api/src/models/v1_0
```

## Start the service (chosen method: manual script)

```bash
cd ~/Desktop/Dev/ai-generative/Local_TTS_Mac
./start-service.sh        # foreground on http://127.0.0.1:8880 — Ctrl-C to stop
```

Verify in another terminal:

```bash
curl -sf http://127.0.0.1:8880/docs >/dev/null && echo "API up"
curl -s http://127.0.0.1:8880/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"kokoro","input":"Hello from my Mac.","voice":"af_heart","response_format":"mp3","speed":1.0}' \
  --output out.mp3 && afplay out.mp3
```

To run it in the background instead: `./start-service.sh >/tmp/kokoro.log 2>&1 &`
(stop with `pkill -f "uvicorn api.src.main:app"`).

## Optional: always-on via launchd

If you later want it to auto-start at login and restart on crash, create
`~/Library/LaunchAgents/com.daniel.kokoro-tts.plist` with the contents below
(CPU mode, loopback, `HF_HUB_OFFLINE=1`, logs to `~/Library/Logs/kokoro-tts{,.err}.log`),
then load it:

```bash
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.daniel.kokoro-tts.plist
launchctl kickstart -k gui/$(id -u)/com.daniel.kokoro-tts
launchctl print gui/$(id -u)/com.daniel.kokoro-tts | head -40   # inspect
launchctl bootout gui/$(id -u)/com.daniel.kokoro-tts            # stop / unload
```

<details><summary>com.daniel.kokoro-tts.plist</summary>

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.daniel.kokoro-tts</string>
  <key>ProgramArguments</key>
  <array>
    <string>/Users/daniel.salib/Desktop/Dev/ai-generative/Kokoro-FastAPI/.venv/bin/uvicorn</string>
    <string>api.src.main:app</string>
    <string>--host</string><string>127.0.0.1</string>
    <string>--port</string><string>8880</string>
  </array>
  <key>WorkingDirectory</key><string>/Users/daniel.salib/Desktop/Dev/ai-generative/Kokoro-FastAPI</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>USE_GPU</key><string>false</string>
    <key>USE_ONNX</key><string>false</string>
    <key>PYTHONPATH</key><string>/Users/daniel.salib/Desktop/Dev/ai-generative/Kokoro-FastAPI:/Users/daniel.salib/Desktop/Dev/ai-generative/Kokoro-FastAPI/api</string>
    <key>MODEL_DIR</key><string>src/models</string>
    <key>VOICES_DIR</key><string>src/voices/v1_0</string>
    <key>WEB_PLAYER_PATH</key><string>/Users/daniel.salib/Desktop/Dev/ai-generative/Kokoro-FastAPI/web</string>
    <key>ESPEAK_DATA_PATH</key><string>/opt/homebrew/opt/espeak-ng/share/espeak-ng-data</string>
    <key>HF_HUB_OFFLINE</key><string>1</string>
    <key>PATH</key><string>/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>StandardOutPath</key><string>/Users/daniel.salib/Library/Logs/kokoro-tts.log</string>
  <key>StandardErrorPath</key><string>/Users/daniel.salib/Library/Logs/kokoro-tts.err.log</string>
</dict>
</plist>
```
</details>

## Call it from other projects

**Easiest — `say.py` (bundled one-command client):**

```bash
python say.py "Hello from my Mac." --voice af_heart --play   # auto-plays
python say.py "Save this to a file." --out note.mp3          # writes a file
echo "from a pipe" | python say.py -                          # reads stdin
```

**Browser (zero code):** open `http://127.0.0.1:8880/web` (player + voice picker + blends).

**Python (OpenAI SDK, drop-in compatible):**

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8880/v1", api_key="not-needed")  # loopback, no auth
resp = client.audio.speech.create(
    model="kokoro", voice="af_heart",     # blends like "af_bella+af_sky" supported
    input="Calling Kokoro from another project.", response_format="mp3", speed=1.0,
)
resp.stream_to_file("out.mp3")
```

**List voices / pick the most human one:** `curl -s http://127.0.0.1:8880/v1/audio/voices`,
or run `python voice_lab.py` to generate a clickable comparison page of every voice.

## Notes

- **Offline:** `HF_HUB_OFFLINE=1` is set in the plist; everything runs with no network once
  the model is cached. Confirm with networking off after the first download.
- **No auth needed:** loopback binding is the security boundary. Do not change `--host` to
  `0.0.0.0` — that would expose it to your network.
- **Coexists** with `mcp_server.py` (stdio, no port) and the CLI. Verify the bind with
  `lsof -nP -iTCP:8880 -sTCP:LISTEN` (should show 127.0.0.1, not *).
- Web UI: http://127.0.0.1:8880/web · Swagger: http://127.0.0.1:8880/docs
