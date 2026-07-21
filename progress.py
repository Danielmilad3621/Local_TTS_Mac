"""Rich progress display for the TTS CLIs.

UI-only — imported by tts_generate.py / batch.py, never by tts_core.py (which
stays pure). Exposes section_paragraph_progress(), a context manager yielding a
callback that matches the existing on_progress(section, total_sections,
paragraph, total_paragraphs) contract used by tts_core.generate_audio.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Iterator

try:
    from rich.progress import (
        BarColumn,
        Progress,
        SpinnerColumn,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )
    _RICH = True
except Exception:  # pragma: no cover - rich should be installed
    _RICH = False


def _build() -> "Progress":
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=None),
        TaskProgressColumn(),
        TextColumn("[cyan]{task.completed}/{task.total}"),
        "•",
        TimeElapsedColumn(),
        TextColumn("ETA"),
        TimeRemainingColumn(),
    )


@contextmanager
def section_paragraph_progress(total_sections: int) -> Iterator[Callable[[int, int, int, int], None]]:
    """Yield an on_progress callback backed by nested rich bars.

    Falls back to a plain stderr callback if rich is unavailable.
    """
    if not _RICH:
        def _plain(section, total_s, paragraph, total_p):
            import sys
            sys.stdout.write(f"\r  Section {section}/{total_s} — Paragraph {paragraph}/{total_p}...")
            sys.stdout.flush()
        try:
            yield _plain
        finally:
            import sys
            sys.stdout.write("\n")
        return

    progress = _build()
    state = {"current_section": 0}
    with progress:
        sec_task = progress.add_task("Sections", total=max(total_sections, 1))
        para_task = progress.add_task("  Paragraphs", total=1)

        def on_progress(section: int, total_s: int, paragraph: int, total_p: int) -> None:
            if section != state["current_section"]:
                if state["current_section"] != 0:
                    progress.update(sec_task, advance=1)
                state["current_section"] = section
                progress.reset(para_task, total=max(total_p, 1))
                progress.update(para_task, description=f"  Section {section}/{total_s}")
            progress.update(para_task, completed=paragraph)

        try:
            yield on_progress
        finally:
            progress.update(para_task, completed=progress.tasks[para_task].total)
            progress.update(sec_task, completed=max(total_sections, 1))
