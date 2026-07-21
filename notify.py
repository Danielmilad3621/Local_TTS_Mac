"""macOS completion notifications for the TTS CLIs.

Fallback chain (best first): terminal-notifier / pync (clickable, reveals the
output in Finder) -> built-in osascript -> a plain stdout line (always runs, so
you get feedback even if macOS suppresses the banner).

macOS 26.x: banners are delivered under the posting app's bundle id (Script
Editor for osascript; terminal-notifier's bundle for the others). The first one
may require allowing that app in System Settings -> Notifications.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional


def _reveal_cmd(open_path: str) -> str:
    p = Path(open_path)
    return f'open -R "{p}"' if p.is_file() else f'open "{p}"'


def _via_terminal_notifier(title, message, sound, open_path) -> bool:
    exe = shutil.which("terminal-notifier")
    if not exe:
        return False
    cmd = [exe, "-title", title, "-message", message, "-group", "local-tts"]
    if sound:
        cmd += ["-sound", "Glass"]
    if open_path:
        cmd += ["-execute", _reveal_cmd(open_path)]
    try:
        subprocess.run(cmd, check=False, capture_output=True, timeout=10)
        return True
    except Exception:
        return False


def _via_pync(title, message, sound, open_path) -> bool:
    try:
        import pync  # type: ignore
    except Exception:
        return False
    kwargs = {"title": title, "group": "local-tts"}
    if sound:
        kwargs["sound"] = "Glass"
    if open_path:
        kwargs["execute"] = _reveal_cmd(open_path)
    try:
        pync.notify(message, **kwargs)
        return True
    except Exception:
        return False


def _via_osascript(title, message, sound, open_path) -> bool:
    exe = shutil.which("osascript") or "/usr/bin/osascript"
    safe_msg = message.replace('"', "'")
    safe_title = title.replace('"', "'")
    script = f'display notification "{safe_msg}" with title "{safe_title}"'
    if sound:
        script += ' sound name "Glass"'
    try:
        subprocess.run([exe, "-e", script], check=False, capture_output=True, timeout=10)
        return True
    except Exception:
        return False


def notify(title: str, message: str, sound: bool = True, open_path: Optional[str] = None) -> None:
    """Post a macOS notification using the best available tool; never raises."""
    delivered = (
        _via_terminal_notifier(title, message, sound, open_path)
        or _via_pync(title, message, sound, open_path)
        or _via_osascript(title, message, sound, open_path)
    )
    suffix = f"\n  {open_path}" if open_path else ""
    print(f"\n{'🔔 ' if delivered else ''}{title}: {message}{suffix}")
