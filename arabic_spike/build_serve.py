"""Validate the 3 spike WAVs and build one self-contained player page per engine.

Writes serve/<engine>/index.html + audio.wav. Each page shows the spoken Arabic
text (RTL), stats, an honest note, and nav links to the other two ports.
"""
from __future__ import annotations

import pathlib
import shutil
import numpy as np
import soundfile as sf

HERE = pathlib.Path(__file__).parent
OUT = HERE.parent / "output" / "arabic_spike"
SERVE = HERE / "serve"

ENGINES = {
    "egtts": {
        "port": 8911,
        "title": "EGTTS V0.1",
        "dialect": "🇪🇬 Egyptian Arabic — dialect",
        "accent": "var(--grn)",
        "runtime": "XTTS-v2 fine-tune · PyTorch · CPU",
        "text_file": "ar_egy.txt",
        "wav": "egtts_egy.wav",
        "speed": "1.9× realtime (≈22 s to render 42 s)",
        "cloning": "Yes — voice cloning (used the bundled Egyptian reference voice)",
        "license": "Apache-2.0 (code) · XTTS base CPML",
        "note": "The only TRUE Egyptian-dialect voice of the three. Most natural timbre, but it's a v0.x fine-tune — listen for occasional ق mispronunciation or odd pacing. Runs on CPU (no MLX), so long notes are ~real-time, not instant.",
    },
    "outetts": {
        "port": 8912,
        "title": "OuteTTS 1.0 (1B)",
        "dialect": "Modern Standard Arabic",
        "accent": "var(--blu)",
        "runtime": "mlx-audio · MLX-native (Apple GPU)",
        "text_file": "ar_msa.txt",
        "wav": "outetts_msa.wav",
        "speed": "0.5× realtime first run (≈57 s to render 28 s — slow; no warm-up)",
        "cloning": "Yes — used its built-in default speaker (English-trained)",
        "license": "Open weights (personal use OK)",
        "note": "MLX-native and multilingual, but Arabic is MSA only (neutral, not Egyptian) and the speaker is a non-Arabic default voice — expect a foreign accent. First-run speed was slow; may warm up. Quality on Arabic is unaudited.",
    },
    "piper": {
        "port": 8913,
        "title": "Piper — ar_JO ‘kareem’",
        "dialect": "MSA · Jordanian (Levantine) accent",
        "accent": "var(--amb)",
        "runtime": "Piper · ONNX · CPU",
        "text_file": "ar_msa.txt",
        "wav": "piper_msa.wav",
        "speed": "Very fast generation (ONNX); spoken pace is slow/deliberate",
        "cloning": "No — single fixed speaker",
        "license": "MIT",
        "note": "The 'just works' baseline: built-in auto-diacritization, instant, rock-solid. But it's a Jordanian accent reading MSA (not Egyptian), flat VITS timbre, and the default pace is draggy (fixable via length-scale).",
    },
}

PAGE = """<!doctype html><html lang="ar"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} — Arabic TTS spike</title>
<style>
:root{{--bg:#0d1117;--panel:#161b22;--ink:#e6edf3;--muted:#9aa7b4;--line:#2a313c;
--grn:#3fb950;--amb:#d29922;--blu:#58a6ff;--accent:{accent}}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}}
.wrap{{max-width:760px;margin:0 auto;padding:28px 20px 70px}}
.nav{{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:22px;font-size:13px}}
.nav a{{text-decoration:none;color:var(--muted);border:1px solid var(--line);border-radius:20px;padding:5px 13px}}
.nav a.cur{{color:#0d1117;background:var(--accent);border-color:var(--accent);font-weight:700}}
h1{{font-size:27px;margin:0 0 4px;letter-spacing:-.02em}}
.badge{{display:inline-block;font-size:13px;font-weight:700;color:#0d1117;background:var(--accent);padding:3px 12px;border-radius:20px;margin-bottom:18px}}
audio{{width:100%;margin:10px 0 6px;height:46px}}
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:18px 0}}
.stat{{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:11px 13px}}
.stat .k{{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted)}}
.stat .v{{font-size:14px;font-weight:600;margin-top:3px}}
.note{{border-left:3px solid var(--accent);background:rgba(255,255,255,.03);padding:12px 16px;border-radius:0 8px 8px 0;margin:18px 0;color:var(--ink);font-size:14.5px}}
.txt{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:18px 20px;margin-top:14px}}
.txt h3{{margin:0 0 10px;font-size:13px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted)}}
.ar{{direction:rtl;text-align:right;font-size:21px;line-height:2.1;font-family:"Geeza Pro","Damascus",-apple-system,serif}}
.foot{{color:var(--muted);font-size:12.5px;margin-top:26px}}
</style></head><body><div class="wrap">
<div class="nav">{nav}</div>
<h1>{title}</h1>
<div class="badge">{dialect}</div>
<audio controls preload="metadata" src="audio.wav"></audio>
<div class="stats">
<div class="stat"><div class="k">Duration</div><div class="v">{dur:.1f}s @ {sr} Hz</div></div>
<div class="stat"><div class="k">Speed</div><div class="v">{speed}</div></div>
<div class="stat"><div class="k">Runtime</div><div class="v">{runtime}</div></div>
<div class="stat"><div class="k">Voice cloning</div><div class="v">{cloning}</div></div>
<div class="stat"><div class="k">License</div><div class="v">{license}</div></div>
<div class="stat"><div class="k">Peak / RMS</div><div class="v">{peak:.2f} / {rms:.3f}</div></div>
</div>
<div class="note">{note}</div>
<div class="txt"><h3>Text it spoke ({text_file})</h3><div class="ar">{ar}</div></div>
<p class="foot">Same source English note for all three; translated locally by qwen3 (Ollama). EGTTS got the Egyptian translation; OuteTTS &amp; Piper got the MSA translation. Generated offline on your M4 Max — no cloud, no API.</p>
</div></body></html>"""


def stats(wav: pathlib.Path):
    data, sr = sf.read(str(wav))
    if data.ndim > 1:
        data = data.mean(axis=1)
    peak = float(np.max(np.abs(data))) if len(data) else 0.0
    rms = float(np.sqrt(np.mean(data**2))) if len(data) else 0.0
    return len(data) / sr, sr, peak, rms


def main() -> int:
    keys = list(ENGINES)
    SERVE.mkdir(exist_ok=True)
    print("validation + build:")
    for key, e in ENGINES.items():
        wav = OUT / e["wav"]
        dur, sr, peak, rms = stats(wav)
        status = "OK" if (peak > 0.05 and dur > 3) else "⚠ CHECK (silent/short?)"
        print(f"  {key:8s} {dur:6.1f}s  peak={peak:.2f} rms={rms:.3f}  {status}")
        d = SERVE / key
        d.mkdir(exist_ok=True)
        shutil.copy(wav, d / "audio.wav")
        ar = (HERE / e["text_file"]).read_text(encoding="utf-8").strip().replace("\n", "<br><br>")
        nav = " ".join(
            f'<a class="{"cur" if k==key else ""}" href="http://localhost:{ENGINES[k]["port"]}/">{ENGINES[k]["title"]}</a>'
            for k in keys
        )
        html = PAGE.format(dur=dur, sr=sr, peak=peak, rms=rms, ar=ar, nav=nav, **e)
        (d / "index.html").write_text(html, encoding="utf-8")
    print(f"\nserve dirs ready under {SERVE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
