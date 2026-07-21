# bilingual — English + Arabic narration of a Markdown note

Narrate a note that mixes **English** and **Egyptian Arabic** into one audio file,
sending each language to the engine that does it best — fully on-device:

| Language | Engine | Venv |
|---|---|---|
| English | Kokoro-82M (MLX) — the `/tts` engine | main `venv/` |
| Arabic  | Habibi-TTS (F5, Specialized/EGY) — the `arabic_spike` engine | `arabic_spike/venv-habibi/` |

The two engines have incompatible torch stacks, so they run in separate venvs and
their audio is stitched together afterwards.

## Why a custom segmenter

A bilingual note mixes the two languages *inside the same sentence*:

> "He says: *'God was manifested in the flesh'* — **اللهُ ظهرَ في الجسد**."

So routing by paragraph is impossible. `segment.py` splits the cleaned markdown
into **language runs** (a maximal stretch of one script, with digits/punctuation
absorbed), and the natural by-product is a pleasant bilingual read — the Arabic
term followed immediately by its English gloss, exactly how the lesson teaches
(`التجسّد` → "Incarnation", `بغير اختلاط` → "without mixing").

## Usage

```bash
PY=~/Desktop/Dev/ai-generative/Local_TTS_Mac/venv/bin/python

# inspect the split first (no GPU, instant) — always do this on a new note
$PY bilingual/segment.py "note.md" --preview --out /tmp/segments.json

# full narration -> one mp3 next to the note (+ per-section files)
$PY bilingual/narrate.py "note.md" --per-section

# explicit destination, faster/lower-quality Arabic, English British voice
$PY bilingual/narrate.py "note.md" --out ~/Desktop/note.mp3 \
    --en-voice bf_emma --ar-nfe 16
```

### Testing on a slice (cheap)

```bash
# only the first 24 segments of section 4
$PY bilingual/narrate.py "note.md" --sections 4 --limit 24 --out /tmp/sample.mp3 \
    --workdir /tmp/narrate_sample

# re-stitch from already-rendered clips without re-synthesizing
$PY bilingual/narrate.py "note.md" --skip-synth --workdir /tmp/narrate_sample --out /tmp/restitch.mp3
```

## Key flags (`narrate.py`)

- `--en-voice af_heart` / `--en-speed 0.95` — Kokoro voice/speed (see `tts_generate.py --list-voices`).
- `--ar-ref ref_salma.wav` / `--ar-ref-text "…"` — Arabic reference voice to clone (default: the clean Egyptian "Salma" in `arabic_spike/`). Supply your own WAV + transcript for a different voice.
- `--ar-nfe 32` — Habibi quality steps (higher = better/slower; 16 is a fast draft).
- `--ar-speed 1.0` — Arabic speaking rate.
- `--per-section` — also write one MP3 per `##` section under `<out>_sections/`.
- `--sections 4,5` / `--limit N` — render a subset (testing).
- `--skip-synth` — reuse clips already in `--workdir`, only re-stitch (fast iteration on pauses/levels).

## How it fits together

```
segment.py        pure: markdown -> [Segment(lang, text, section, block, ...)]
english_batch.py  main venv: load Kokoro once -> clips/en_<gidx>.wav
arabic_batch.py   venv-habibi: load Habibi once -> clips/ar_<gidx>.wav
narrate.py        orchestrates the above, then:
                    - RMS-level-matches each clip (the two engines differ in loudness)
                    - inserts structured pauses (section > block > utterance > lang-switch)
                    - concatenates in reading order
                    - EBU-R128 loudness-normalizes the mix
                    - exports mp3 (+ per-section)
```

Both engines emit 24 kHz mono, so concatenation is sample-accurate. Per-clip
failures are logged and replaced with a short silence — a single bad run never
aborts a 30-minute render (reported as `missing_clips` in the final RESULT).

## Notes & limits

- **Embedded foreign words.** Because routing is per-run, an English word inside
  an Arabic clause is split out and spoken by Kokoro (and vice-versa), so each
  engine only ever sees its own script. No engine mispronounces the other language.
- **Numbers.** Arabic digits are converted to Arabic words before synthesis
  (Habibi mis-reads bare digits); English digits are read natively by Kokoro.
- **Symbols.** `≈ → · & % / …` and emoji are normalized/stripped to spoken form;
  `/` between a bilingual pair becomes a short pause.
- **Markdown.** Unlike the vault audio convention, blockquotes/headings/tables are
  treated as **content** here (a study note's quotes ARE the script).
