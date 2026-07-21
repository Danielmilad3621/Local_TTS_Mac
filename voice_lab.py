#!/usr/bin/env python3
"""voice_lab.py — audition every TTS voice with one canonical sample, then pick by ear.

Generates the SAME sample sentence with every voice (so only the voice varies), writes
one file per voice, and emits a self-contained HTML page with an <audio> player, a 1-5
rating and a notes box per voice (saved in your browser), plus a favourites filter.

Two sources:
  --via api  (default)  enumerate the running Kokoro-FastAPI server and POST each voice.
                        Covers ALL ~50 server voices (incl. af_v0*, af_jadzia, am_santa...).
  --via mlx             drive the local backends directly, so you can also sample the
                        bigger models, e.g.  --via mlx --backend chatterbox

Examples:
  python voice_lab.py                                  # all Kokoro-FastAPI voices via API
  python voice_lab.py --sample "Your own test line."   # custom sample sentence
  python voice_lab.py --via mlx --backend mlx          # local Kokoro (MLX) voices
  python voice_lab.py --via mlx --backend chatterbox --ref-audio me.wav

Then open:  output/voice_lab/index.html
(If the browser blocks file:// audio:  cd output/voice_lab && python3 -m http.server 8000)

Env: TTS_API (default http://127.0.0.1:8880)
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

import tts_core

API = os.environ.get("TTS_API", "http://127.0.0.1:8880").rstrip("/")
BASE = Path(__file__).resolve().parent / "output" / "voice_lab"

# A prosody-stressing passage: a date + currency (number handling), a question (rising
# intonation), emphasis (BEST / I'd), and an em-dash + ellipsis (pausing).
DEFAULT_SAMPLE = (
    "On March 3rd, 1984, she paid $42.50 for two tickets — but were they really worth it? "
    "Absolutely. This is the BEST decision I've made all year... and I'd do it again "
    "in a heartbeat."
)

_GROUPS = ("af_", "am_", "bf_", "bm_")


def group_of(voice: str) -> str:
    for p in _GROUPS:
        if voice.startswith(p):
            return p
    return "other"


# --------------------------------------------------------------------------- #
# Voice enumeration
# --------------------------------------------------------------------------- #

def api_voices() -> list[str]:
    """GET /v1/audio/voices. Handles both {"voices":[{id,name}]} and bare-string shapes."""
    try:
        with urllib.request.urlopen(f"{API}/v1/audio/voices", timeout=30) as r:
            data = json.loads(r.read())
    except urllib.error.URLError as e:
        sys.exit(f"Error: couldn't reach {API} ({e.reason}). Start it: ./start-service.sh")
    raw = data.get("voices", data) if isinstance(data, dict) else data
    voices = []
    for v in raw:
        voices.append(v.get("id") if isinstance(v, dict) else v)
    return [v for v in voices if v]


# --------------------------------------------------------------------------- #
# Synthesis per source
# --------------------------------------------------------------------------- #

def sample_via_api(voices, sample, fmt, speed, out_dir, rebuild):
    made = 0
    for v in voices:
        path = out_dir / f"{v}.{fmt}"
        if path.exists() and not rebuild:
            continue
        payload = json.dumps({
            "model": "kokoro", "input": sample, "voice": v,
            "speed": speed, "response_format": fmt,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{API}/v1/audio/speech", data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                path.write_bytes(r.read())
            made += 1
            print(f"  + {v}")
        except Exception as e:  # noqa: BLE001 - report and keep going
            print(f"  ! {v} failed: {e}")
    return made


def sample_via_mlx(backend, voices, sample, fmt, speed, out_dir, rebuild):
    import numpy as np
    import soundfile as sf

    made = 0
    for v in voices:
        final = out_dir / f"{v}.{fmt}"
        if final.exists() and not rebuild:
            continue
        try:
            segs = [s for s in backend.synthesize(sample, v, speed) if s is not None and len(s)]
            if not segs:
                print(f"  ! {v} produced no audio")
                continue
            audio = np.concatenate(segs)
            wav = out_dir / f"{v}.wav"
            sf.write(str(wav), audio, tts_core.SAMPLE_RATE)
            if fmt == "mp3":
                if not tts_core.wav_to_mp3(str(wav), str(final)):
                    final = wav  # ffmpeg missing -> keep the wav
            made += 1
            print(f"  + {v}")
        except Exception as e:  # noqa: BLE001
            print(f"  ! {v} failed: {e}")
    return made


# --------------------------------------------------------------------------- #
# HTML compare page
# --------------------------------------------------------------------------- #

def build_index(sample: str) -> Path:
    """Scan output/voice_lab/<source>/*.{mp3,wav} and (re)write a self-contained index.html."""
    sources: dict[str, list[tuple[str, str]]] = {}
    for sub in sorted(p for p in BASE.iterdir() if p.is_dir()):
        files = sorted(f for f in sub.iterdir() if f.suffix in (".mp3", ".wav"))
        if files:
            sources[sub.name] = [(f.stem, f"{sub.name}/{f.name}") for f in files]

    total = sum(len(v) for v in sources.values())
    cards_html = []
    for source, items in sources.items():
        nice = {"api": "Kokoro-FastAPI (API)"}.get(source, source.replace("mlx-", "MLX: "))
        cards_html.append(f'<h2 class="src">{html.escape(nice)} '
                          f'<span class="count">{len(items)} voices</span></h2>')
        by_group: dict[str, list[tuple[str, str]]] = {}
        for voice, rel in items:
            by_group.setdefault(group_of(voice), []).append((voice, rel))
        for g in (*_GROUPS, "other"):
            if g not in by_group:
                continue
            cards_html.append(f'<h3 class="grp">{html.escape(g)}</h3><div class="grid">')
            for voice, rel in by_group[g]:
                cid = f"{source}/{voice}"
                cards_html.append(
                    f'<div class="card" data-id="{html.escape(cid)}" '
                    f'data-voice="{html.escape(voice)}">'
                    f'<div class="row1"><span class="vid">{html.escape(voice)}</span>'
                    f'<button class="favbtn" title="favourite">☆</button></div>'
                    f'<audio controls preload="none" src="{html.escape(rel)}"></audio>'
                    f'<div class="row2">'
                    f'<select class="rating"><option value="">— rate —</option>'
                    f'<option>1</option><option>2</option><option>3</option>'
                    f'<option>4</option><option>5</option></select>'
                    f'<input class="notes" placeholder="notes…"></div></div>'
                )
            cards_html.append('</div>')

    page = _PAGE_TEMPLATE.format(
        sample=html.escape(sample),
        total=total,
        cards="\n".join(cards_html) or "<p>No samples yet — run the generator first.</p>",
    )
    out = BASE / "index.html"
    out.write_text(page, encoding="utf-8")
    return out


_PAGE_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Voice Lab — TTS voice comparison</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font: 15px/1.5 -apple-system, system-ui, sans-serif; margin: 0; padding: 1.2rem 1.4rem 4rem; }}
  h1 {{ margin: 0 0 .2rem; font-size: 1.4rem; }}
  .sample {{ background: #8881; border-left: 3px solid #888; padding: .6rem .8rem; border-radius: 6px;
             margin: .6rem 0 1rem; font-style: italic; max-width: 70ch; }}
  .controls {{ position: sticky; top: 0; background: Canvas; padding: .6rem 0; z-index: 5;
               display: flex; gap: .8rem; align-items: center; flex-wrap: wrap;
               border-bottom: 1px solid #8884; }}
  .controls input[type=text] {{ padding: .4rem .6rem; border: 1px solid #8886; border-radius: 6px;
                                min-width: 12rem; }}
  h2.src {{ margin: 1.6rem 0 .2rem; font-size: 1.15rem; }}
  h2 .count, h3 {{ font-weight: 400; color: #888; }}
  h3.grp {{ margin: .8rem 0 .3rem; font-size: .8rem; letter-spacing: .04em; text-transform: uppercase; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: .7rem; }}
  .card {{ border: 1px solid #8884; border-radius: 10px; padding: .6rem .7rem; }}
  .card.fav {{ border-color: goldenrod; background: #f1c40f12; }}
  .card.hide {{ display: none; }}
  .row1 {{ display: flex; justify-content: space-between; align-items: center; }}
  .vid {{ font-weight: 600; font-family: ui-monospace, monospace; }}
  .favbtn {{ border: 0; background: none; font-size: 1.2rem; cursor: pointer; color: goldenrod; }}
  audio {{ width: 100%; margin: .4rem 0; }}
  .row2 {{ display: flex; gap: .4rem; }}
  .rating {{ flex: 0 0 auto; }}
  .notes {{ flex: 1 1 auto; min-width: 0; padding: .25rem .4rem; border: 1px solid #8886; border-radius: 6px; }}
  button.act {{ padding: .4rem .7rem; border: 1px solid #8886; border-radius: 6px; background: #8881; cursor: pointer; }}
</style></head>
<body>
<h1>🎙️ Voice Lab <span style="font-weight:400;color:#888">— {total} voices</span></h1>
<div class="sample">{sample}</div>
<div class="controls">
  <input type="text" id="filter" placeholder="filter voices…">
  <label><input type="checkbox" id="favonly"> ★ favourites only</label>
  <button class="act" id="export">Export ratings (JSON)</button>
</div>
{cards}
<script>
const PFX = "vl:";
const key = id => PFX + id;

function hydrate() {{
  document.querySelectorAll('.card').forEach(c => {{
    const s = JSON.parse(localStorage.getItem(key(c.dataset.id)) || '{{}}');
    if (s.rating) c.querySelector('.rating').value = s.rating;
    if (s.notes)  c.querySelector('.notes').value  = s.notes;
    if (s.fav) {{ c.classList.add('fav'); c.querySelector('.favbtn').textContent = '★'; }}
  }});
}}
function persist(c) {{
  localStorage.setItem(key(c.dataset.id), JSON.stringify({{
    rating: c.querySelector('.rating').value,
    notes:  c.querySelector('.notes').value,
    fav:    c.classList.contains('fav'),
  }}));
}}
document.addEventListener('change', e => {{
  const c = e.target.closest('.card'); if (c) persist(c);
}});
document.addEventListener('click', e => {{
  if (e.target.classList.contains('favbtn')) {{
    const c = e.target.closest('.card');
    c.classList.toggle('fav');
    e.target.textContent = c.classList.contains('fav') ? '★' : '☆';
    persist(c); applyFilter();
  }}
}});
const fInput = document.getElementById('filter');
const favOnly = document.getElementById('favonly');
function applyFilter() {{
  const q = fInput.value.trim().toLowerCase();
  document.querySelectorAll('.card').forEach(c => {{
    const okText = !q || c.dataset.voice.toLowerCase().includes(q);
    const okFav  = !favOnly.checked || c.classList.contains('fav');
    c.classList.toggle('hide', !(okText && okFav));
  }});
}}
fInput.addEventListener('input', applyFilter);
favOnly.addEventListener('change', applyFilter);
document.getElementById('export').addEventListener('click', () => {{
  const out = {{}};
  for (let i = 0; i < localStorage.length; i++) {{
    const k = localStorage.key(i);
    if (k.startsWith(PFX)) out[k.slice(PFX.length)] = JSON.parse(localStorage.getItem(k));
  }}
  const a = document.createElement('a');
  a.href = 'data:application/json,' + encodeURIComponent(JSON.stringify(out, null, 2));
  a.download = 'voice-ratings.json'; a.click();
}});
hydrate();
</script>
</body></html>
"""


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser(description="Audition TTS voices side by side.")
    ap.add_argument("--via", choices=["api", "mlx"], default="api",
                    help="api: the running Kokoro-FastAPI server (default). mlx: local backends.")
    ap.add_argument("--backend", default="mlx",
                    help="(--via mlx) backend: mlx, torch, chatterbox, ...")
    ap.add_argument("--sample", default=DEFAULT_SAMPLE, help="Sample sentence to speak.")
    ap.add_argument("--format", default="mp3", choices=["mp3", "wav"], dest="fmt")
    ap.add_argument("--speed", type=float, default=0.95)
    ap.add_argument("--ref-audio", default=os.environ.get("TTS_REF_AUDIO"),
                    help="(chatterbox) reference WAV for voice cloning")
    ap.add_argument("--rebuild", action="store_true", help="Regenerate even if a file exists.")
    ap.add_argument("--index-only", action="store_true", help="Just rebuild index.html.")
    args = ap.parse_args()

    sample = tts_core.clean_markdown(args.sample)

    if args.index_only:
        out = build_index(sample)
        print(f"\nRebuilt {out}")
        return

    if args.via == "api":
        source = "api"
        out_dir = BASE / source
        out_dir.mkdir(parents=True, exist_ok=True)
        voices = api_voices()
        print(f"Sampling {len(voices)} voices via API ({API}) -> {out_dir}")
        made = sample_via_api(voices, sample, args.fmt, args.speed, out_dir, args.rebuild)
    else:
        from backends import BackendUnavailable, get_backend
        source = f"mlx-{args.backend}"
        out_dir = BASE / source
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            backend = get_backend(args.backend, ref_audio=args.ref_audio)
        except BackendUnavailable as e:
            sys.exit(f"Error: {e}")
        if hasattr(backend, "warmup"):
            backend.warmup()
        voices = list(backend.available_voices().keys()) or [args.backend]
        print(f"Sampling {len(voices)} voice(s) via {backend.name} -> {out_dir}")
        made = sample_via_mlx(backend, voices, sample, args.fmt, args.speed, out_dir, args.rebuild)

    out = build_index(sample)
    print(f"\nGenerated {made} new sample(s). Open: {out}")
    print(f"  (if file:// audio is blocked:  cd {BASE} && python3 -m http.server 8000)")


if __name__ == "__main__":
    main()
