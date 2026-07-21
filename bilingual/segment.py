#!/usr/bin/env python3
"""segment.py — turn a mixed English/Arabic Markdown note into an ordered list of
single-language "segments", each tagged with the engine that should speak it.

Why this exists
---------------
The local TTS stack has two engines that live in two incompatible venvs:
  * English  -> Kokoro (MLX) in the main venv
  * Arabic   -> Habibi-TTS (F5) in arabic_spike/venv-habibi
A bilingual note mixes the two *inside the same sentence* (e.g.
  "He says: 'God was manifested in the flesh' — اللهُ ظهرَ في الجسد").
So we cannot route by paragraph; we route by **language run**: a maximal stretch
of one script (Arabic vs Latin), with neutral characters (digits, punctuation,
spaces, symbols) absorbed into the surrounding run.

This module is pure (no torch / no audio). It produces a JSON manifest the two
batch drivers and the stitcher consume. Run it standalone to inspect the split
before spending any GPU time:

    python segment.py "/path/to/lesson.md" --out /tmp/segments.json --preview
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from dataclasses import asdict, dataclass

# --------------------------------------------------------------------------- #
# Character classes
# --------------------------------------------------------------------------- #
# Broad "is this an Arabic-script character" test (letters, marks, digits,
# presentation forms). Used to decide a run is Arabic.
_ARABIC_ANY = (
    "؀-ۿ"      # Arabic
    "ݐ-ݿ"      # Arabic Supplement
    "ࢠ-ࣿ"      # Arabic Extended-A
    "ﭐ-﷿"      # Presentation Forms-A
    "ﹰ-﻿"      # Presentation Forms-B
)
_ARABIC_LETTER_RE = re.compile(r"[ء-يٱ-ۓﭐ-﷿ﹰ-﻿]")
_ARABIC_ANY_RE = re.compile(f"[{_ARABIC_ANY}]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_DIGIT_RE = re.compile(r"[0-9٠-٩]")

# Symbols we want spoken as words (run BEFORE emoji stripping so arrows survive).
_SYMBOL_REPLACEMENTS = [
    ("≈", " about "),
    ("→", " ... "),
    ("⇒", " ... "),
    ("…", "... "),
    ("•", ", "),
    ("·", ", "),
    ("&", " and "),
    ("%", " percent "),
    ("™", " "),
]

# English tokens a TTS voice mangles or that read better expanded.
_EN_TOKENS = {
    "TL;DR": "T L D R",
    "H.H.": "His Holiness",
    "1 Tim 3:16": "First Timothy three sixteen",
    "1 Timothy 3:16": "First Timothy three sixteen",
    "1 Tim": "First Timothy",
    "1 Timothy": "First Timothy",
    "mia physis tou Theou Logou sesarkomene": "mia physis too Theou Logou sesarkomenee",
}

# Emoji / pictograph / dingbat blocks to delete (after symbol replacement).
_EMOJI_RE = re.compile(
    "["
    "\U0001F000-\U0001FAFF"   # emoji & pictographs, flags, symbols
    "\U00002600-\U000027BF"   # misc symbols + dingbats (�only the pictographic ones)
    "\U00002300-\U000023FF"   # technical (⏱ ⏰ etc.)
    "\U00002B00-\U00002BFF"   # arrows/stars block (decorative)
    "\U0001F1E6-\U0001F1FF"   # regional indicators (flags)
    "✅✔✖✨⚠⁉‼"
    "️‍⃣"      # variation selector, ZWJ, keycap
    "]+",
    flags=re.UNICODE,
)

# Characters that are pure "edge noise" on a run boundary (strip from both ends).
_EDGE_NOISE = " \t\r\n—–-·|/\\\"'«»“”‘’*_=+:;,.()[]{}<>"
# but keep terminal sentence punctuation if it's the only meaningful tail — handled below.


# --------------------------------------------------------------------------- #
# Markdown -> ordered utterances
# --------------------------------------------------------------------------- #
@dataclass
class Utterance:
    """One logical spoken line (a paragraph, list item, table row, quote, heading)."""
    text: str            # cleaned, symbols normalized, ready to be split into runs
    section_idx: int     # which top-level (##) section it belongs to
    block_id: int        # paragraph/group id (controls inter-block pause)
    is_section_head: bool = False
    kind: str = "para"   # para | head | quote | list | table


_FRONTMATTER_RE = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")  # |---|:--:|
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_ORDERED_RE = re.compile(r"^\s*(\d+|[٠-٩]+)[.)]\s+(.*)$")
_BULLET_RE = re.compile(r"^\s*[-*+]\s+(.*)$")
_QUOTE_RE = re.compile(r"^\s*>\s?(.*)$")
_HRULE_RE = re.compile(r"^\s*-{3,}\s*$")
_INLINE_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_WIKILINK_RE = re.compile(r"\[\[([^\]]+)\]\]")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_EMPH_RE = re.compile(r"(\*\*|__|\*|_)(.+?)\1")


def _clean_inline(text: str) -> str:
    """Strip inline markdown (links, code, images, emphasis) keeping the words."""
    text = _IMAGE_RE.sub("", text)
    text = _INLINE_LINK_RE.sub(r"\1", text)
    text = _WIKILINK_RE.sub(r"\1", text)
    text = _INLINE_CODE_RE.sub(r"\1", text)
    # apply emphasis stripping twice to catch nested **_x_**
    text = _EMPH_RE.sub(r"\2", text)
    text = _EMPH_RE.sub(r"\2", text)
    return text


def normalize_symbols(text: str) -> str:
    """Spoken-form symbol replacement + emoji removal + whitespace collapse."""
    for token, spoken in _EN_TOKENS.items():
        text = text.replace(token, spoken)
    for sym, spoken in _SYMBOL_REPLACEMENTS:
        text = text.replace(sym, spoken)
    # "St Mary" / "St Paul" -> "Saint ..."  (avoid 'St.' street ambiguity)
    text = re.sub(r"\bSt\.?\s+(?=[A-Z؀-ۿ])", "Saint ", text)
    # bilingual separator slash -> spoken pause between the two language tokens
    text = text.replace("/", " — ")
    text = _EMOJI_RE.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def parse_utterances(md: str) -> list[Utterance]:
    """Parse markdown into an ordered list of utterances, preserving reading order.

    Blockquotes, headings, list items and table rows are all treated as CONTENT
    here (this is a study note where the quotes ARE the script), unlike the vault
    audio convention that strips blockquotes.
    """
    md = _FRONTMATTER_RE.sub("", md)
    lines = md.splitlines()
    utts: list[Utterance] = []
    section_idx = 0
    block_id = 0
    i = 0
    n = len(lines)

    def push(text: str, *, kind: str, head: bool = False) -> None:
        nonlocal block_id
        text = normalize_symbols(_clean_inline(text))
        if text and re.search(r"[A-Za-z0-9" + _ARABIC_ANY + r"]", text):
            utts.append(Utterance(text=text, section_idx=section_idx,
                                  block_id=block_id, is_section_head=head, kind=kind))

    while i < n:
        raw = lines[i]
        line = raw.rstrip()

        if not line.strip() or _HRULE_RE.match(line):
            block_id += 1            # blank line / hr => block boundary
            i += 1
            continue

        m = _HEADING_RE.match(line)
        if m:
            level = len(m.group(1))
            heading_text = m.group(2)
            # strip "0 ·", "٢.١ —" style numbering ornamentation but keep the name
            heading_text = re.sub(r"^[\s\d٠-٩.··—\-]+", "", heading_text)
            if level <= 2:
                section_idx += 1
            block_id += 1
            push(heading_text, kind="head", head=(level <= 2))
            block_id += 1
            i += 1
            continue

        # table: a run of lines starting with optional spaces then '|'
        if line.lstrip().startswith("|"):
            block_id += 1
            while i < n and lines[i].lstrip().startswith("|"):
                row = lines[i].strip()
                i += 1
                if _TABLE_SEP_RE.match(row):
                    continue
                cells = [c.strip() for c in row.strip("|").split("|")]
                cells = [c for c in cells if c]
                if cells:
                    push(" — ".join(cells), kind="table")
                    block_id += 1
            continue

        # blockquote: collect consecutive '>' lines into one utterance group
        if _QUOTE_RE.match(line):
            block_id += 1
            buf: list[str] = []
            while i < n and _QUOTE_RE.match(lines[i].rstrip()):
                inner = _QUOTE_RE.match(lines[i].rstrip()).group(1)
                if not inner.strip():
                    if buf:
                        push(" ".join(buf), kind="quote")
                        block_id += 1
                        buf = []
                else:
                    buf.append(inner)
                i += 1
            if buf:
                push(" ".join(buf), kind="quote")
                block_id += 1
            continue

        # ordered list item
        m = _ORDERED_RE.match(line)
        if m:
            block_id += 1
            while i < n:
                mm = _ORDERED_RE.match(lines[i].rstrip())
                if not mm:
                    break
                num, item = mm.group(1), mm.group(2)
                push(f"{num}. {item}", kind="list")
                block_id += 1
                i += 1
            continue

        # bullet list item
        if _BULLET_RE.match(line):
            block_id += 1
            while i < n:
                mm = _BULLET_RE.match(lines[i].rstrip())
                if not mm:
                    break
                push(mm.group(1), kind="list")
                block_id += 1
                i += 1
            continue

        # plain paragraph: gather consecutive non-structural lines
        buf = [line.strip()]
        i += 1
        while i < n:
            nxt = lines[i].rstrip()
            if (not nxt.strip() or _HRULE_RE.match(nxt) or _HEADING_RE.match(nxt)
                    or nxt.lstrip().startswith("|") or _QUOTE_RE.match(nxt)
                    or _ORDERED_RE.match(nxt) or _BULLET_RE.match(nxt)):
                break
            buf.append(nxt.strip())
            i += 1
        block_id += 1
        push(" ".join(buf), kind="para")

    return utts


# --------------------------------------------------------------------------- #
# Language-run splitting
# --------------------------------------------------------------------------- #
def _classify(ch: str) -> str:
    if _ARABIC_ANY_RE.match(ch):
        return "ar"
    if _LATIN_LETTER_RE.match(ch):
        return "lat"
    return "neu"


def split_runs(text: str) -> list[tuple[str, str]]:
    """Split a string into [(lang, run_text), ...] where lang in {'ar','en'}.

    Neutral characters attach to the current (preceding) run. Runs that contain
    no meaningful letter/digit for their language are dropped. Edge punctuation
    is trimmed but terminal sentence marks are preserved.
    """
    runs: list[tuple[str, list[str]]] = []
    cur: str | None = None
    buf: list[str] = []
    for ch in text:
        c = _classify(ch)
        if c == "neu":
            buf.append(ch)
            continue
        if cur is None:
            cur, buf = c, [ch]
        elif c == cur:
            buf.append(ch)
        else:
            runs.append((cur, buf))
            cur, buf = c, [ch]
    if cur is not None:
        runs.append((cur, buf))

    out: list[tuple[str, str]] = []
    for lang, chars in runs:
        s = "".join(chars)
        # remember a meaningful terminal mark before trimming edges
        tail = ""
        mt = re.search(r"[.?!؟]\s*$", s)
        if mt:
            tail = mt.group(0).strip()
        s = s.strip(_EDGE_NOISE)
        if not s:
            continue
        if lang == "ar":
            if not _ARABIC_LETTER_RE.search(s):
                continue
        else:  # latin
            if not (_LATIN_LETTER_RE.search(s) or _DIGIT_RE.search(s)):
                continue
        if tail and not s.endswith(tail):
            s = s + tail
        out.append(("ar" if lang == "ar" else "en", s))

    # merge adjacent same-language runs (can happen after dropping a tiny run)
    merged: list[tuple[str, str]] = []
    for lang, s in out:
        if merged and merged[-1][0] == lang:
            merged[-1] = (lang, merged[-1][1] + " " + s)
        else:
            merged.append((lang, s))
    return merged


# --------------------------------------------------------------------------- #
# Top level: build the ordered segment list
# --------------------------------------------------------------------------- #
@dataclass
class Segment:
    gidx: int
    lang: str           # 'en' | 'ar'
    text: str
    section_idx: int
    block_id: int
    utt_idx: int
    is_section_head: bool


def build_segments(md: str) -> list[Segment]:
    utts = parse_utterances(md)
    segments: list[Segment] = []
    gidx = 0
    for utt_idx, utt in enumerate(utts):
        for lang, run in split_runs(utt.text):
            run = run.strip()
            if not run:
                continue
            segments.append(Segment(
                gidx=gidx, lang=lang, text=run, section_idx=utt.section_idx,
                block_id=utt.block_id, utt_idx=utt_idx,
                is_section_head=utt.is_section_head,
            ))
            gidx += 1
    return segments


def main() -> int:
    ap = argparse.ArgumentParser(description="Segment a bilingual markdown note.")
    ap.add_argument("md", help="path to the .md file")
    ap.add_argument("--out", help="write segments JSON here")
    ap.add_argument("--preview", action="store_true", help="print a readable preview")
    args = ap.parse_args()

    md = pathlib.Path(args.md).read_text(encoding="utf-8")
    segments = build_segments(md)

    en = [s for s in segments if s.lang == "en"]
    ar = [s for s in segments if s.lang == "ar"]
    en_chars = sum(len(s.text) for s in en)
    ar_chars = sum(len(s.text) for s in ar)
    print(f"segments: {len(segments)}  (en={len(en)}, ar={len(ar)})")
    print(f"chars:    en={en_chars}  ar={ar_chars}")
    print(f"sections: {max((s.section_idx for s in segments), default=0)}")

    if args.preview:
        print("\n--- preview (first 60) ---")
        for s in segments[:60]:
            tag = "EN" if s.lang == "en" else "AR"
            head = "  [H]" if s.is_section_head else "     "
            preview = s.text if len(s.text) <= 90 else s.text[:87] + "..."
            print(f"{s.gidx:4d} s{s.section_idx:02d} b{s.block_id:03d} {tag}{head} {preview}")

    if args.out:
        pathlib.Path(args.out).write_text(
            json.dumps([asdict(s) for s in segments], ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
