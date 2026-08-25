from __future__ import annotations

import os
from typing import Iterable, List, Optional

from .whisper_utils import TranscriptSegment


def _to_centis(seconds: float) -> int:
    if seconds < 0:
        seconds = 0.0
    return int(round(seconds * 100))


def _fmt_centis(total_centis: int) -> str:
    minutes, rem = divmod(total_centis, 6000)
    secs, centis = divmod(rem, 100)
    return f"[{minutes:02d}:{secs:02d}.{centis:02d}]"


def _fmt_time(seconds: float) -> str:
    return _fmt_centis(_to_centis(seconds))


def write_lrc(
    segments: Iterable[TranscriptSegment],
    output_path: str,
    title: Optional[str] = None,
    artists: Optional[str] = None,
) -> None:
    lines: List[str] = []
    if title:
        lines.append(f"[ti:{title}]")
    if artists:
        lines.append(f"[ar:{artists}]")

    # Players key on the timestamp tag and show one line per instant, so two
    # speakers landing on the same centisecond would hide one of the lines.
    last_centis = -1
    for seg in segments:
        text = " ".join(seg.text.split())
        if not text:
            continue
        centis = _to_centis(seg.start)
        if centis <= last_centis:
            centis = last_centis + 1
        last_centis = centis
        speaker = seg.speaker or "Speaker"
        lines.append(f"{_fmt_centis(centis)} {speaker}: {text}")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
