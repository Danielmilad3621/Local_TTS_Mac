"""Build a single comparison page hosting the round-2 Arabic samples.

Includes whichever files exist: Edge Salma/Shakir (cloud), Habibi EGY (offline),
and the old EGTTS as a baseline. All spoke the same Egyptian text (ar_egy.txt).
"""
from __future__ import annotations

import pathlib
import shutil
import numpy as np
import soundfile as sf

HERE = pathlib.Path(__file__).parent
OUT = HERE.parent / "output" / "arabic_spike"
SERVE = HERE / "serve_v2"

# order = how they'll appear; first = recommended to try
ENGINES = [
    {
        "file": "edge_salma.mp3", "title": "Azure ‘Salma’ — native Egyptian (female)",
        "kind": "CLOUD · free via Edge-TTS", "accent": "var(--grn)",
        "note": "Microsoft's native Cairene voice. Free (no key), near-paid clarity. Sends text to Microsoft — fine for these synthetic notes; your call for real ones. This is the clarity bar to judge against.",
    },
    {
        "file": "edge_shakir.mp3", "title": "Azure ‘Shakir’ — native Egyptian (male)",
        "kind": "CLOUD · free via Edge-TTS", "accent": "var(--grn)",
        "note": "Same as Salma, male voice. Pick whichever timbre you prefer.",
    },
    {
        "file": "habibi_egy.wav", "title": "Habibi-TTS (EGY) — best OFFLINE",
        "kind": "OFFLINE · 100% on-device", "accent": "var(--blu)",
        "note": "Jan-2026 F5 fine-tune, dedicated Egyptian model, no diacritization, runs on your Mac. Cloned the Salma reference timbre. The honest offline ceiling — judge it vs Salma: how close does on-device get?",
    },
    {
        "file": "egtts_egy.wav", "title": "EGTTS — your previous ‘best of 3’ (baseline)",
        "kind": "OFFLINE · the one you kept", "accent": "var(--amb)",
        "note": "Included only so you can hear the improvement vs round 1. Expected to be the weakest here.",
    },
]

PAGE = """<!doctype html><html lang="ar"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Arabic TTS — round 2 (clarity)</title>
<style>
:root{{--bg:#0d1117;--panel:#161b22;--panel2:#1c2330;--ink:#e6edf3;--muted:#9aa7b4;--line:#2a313c;--grn:#3fb950;--amb:#d29922;--blu:#58a6ff}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}}
.wrap{{max-width:780px;margin:0 auto;padding:30px 20px 80px}}
h1{{font-size:26px;margin:0 0 4px;letter-spacing:-.02em}}
.sub{{color:var(--muted);font-size:14.5px;margin:0 0 22px}}
.txtbox{{background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:16px 20px;margin-bottom:26px}}
.txtbox h3{{margin:0 0 8px;font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted)}}
.ar{{direction:rtl;text-align:right;font-size:19px;line-height:2;font-family:"Geeza Pro","Damascus",serif}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:18px 20px;margin:14px 0;border-left:4px solid var(--accent)}}
.card .top{{display:flex;justify-content:space-between;align-items:baseline;gap:10px;flex-wrap:wrap}}
.card h2{{font-size:18px;margin:0;letter-spacing:-.01em}}
.kind{{font-size:11px;font-weight:700;letter-spacing:.04em;color:var(--accent);white-space:nowrap}}
audio{{width:100%;margin:12px 0 8px;height:44px}}
.meta{{color:var(--muted);font-size:12.5px}}
.note{{color:var(--ink);font-size:14px;margin-top:8px;opacity:.92}}
.foot{{color:var(--muted);font-size:12.5px;margin-top:26px;border-top:1px solid var(--line);padding-top:14px}}
</style></head><body><div class="wrap">
<h1>Arabic TTS — round 2 · clarity</h1>
<p class="sub">Same Egyptian text, every voice. Top = the clarity bar (free cloud) · below = best offline. Verdict: ElevenLabs-clarity Egyptian isn't possible fully offline — judge how close the on-device option gets.</p>
<div class="txtbox"><h3>The Egyptian text they all spoke</h3><div class="ar">{ar}</div></div>
{cards}
<p class="foot">Cloud voices (Salma/Shakir) = Microsoft Edge-TTS, free, native Cairene. Offline (Habibi) = on your M4 Max, nothing leaves the machine. Translation EN→Egyptian by local qwen3. For real private notes, only the offline path keeps data on-device.</p>
</div></body></html>"""

CARD = """<div class="card" style="--accent:{accent}">
<div class="top"><h2>{title}</h2><span class="kind">{kind}</span></div>
<audio controls preload="metadata" src="{fname}"></audio>
<div class="meta">{dur:.1f}s @ {sr} Hz · peak {peak:.2f}</div>
<div class="note">{note}</div></div>"""


def main() -> int:
    SERVE.mkdir(exist_ok=True)
    ar = (HERE / "ar_egy.txt").read_text(encoding="utf-8").strip().replace("\n", "<br><br>")
    cards = []
    for e in ENGINES:
        src = OUT / e["file"]
        if not src.exists():
            print(f"  skip (missing): {e['file']}")
            continue
        data, sr = sf.read(str(src))
        if getattr(data, "ndim", 1) > 1:
            data = data.mean(axis=1)
        dur = len(data) / sr
        peak = float(np.max(np.abs(data))) if len(data) else 0.0
        shutil.copy(src, SERVE / e["file"])
        cards.append(CARD.format(accent=e["accent"], title=e["title"], kind=e["kind"],
                                 fname=e["file"], dur=dur, sr=sr, peak=peak, note=e["note"]))
        print(f"  added: {e['file']}  {dur:.1f}s")
    (SERVE / "index.html").write_text(PAGE.format(ar=ar, cards="\n".join(cards)), encoding="utf-8")
    print(f"page ready at {SERVE/'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
