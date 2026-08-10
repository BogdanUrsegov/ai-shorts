"""Fast static ASS subtitle renderer for local mode."""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Dict, List

OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920
SUBTITLE_FONT_SIZE_MIN = 86
SUBTITLE_FONT_SIZE_MAX = 96
SUBTITLE_MAX_WORDS = 4
SUBTITLE_MIN_WORDS = 3
SUBTITLE_MAX_LINE_CHARS = 22
SUBTITLE_MARGIN_LR = 100
SUBTITLE_MARGIN_BOTTOM = 175
SUBTITLE_OUTLINE = 6
SUBTITLE_SHADOW = 3
SUBTITLE_FADE_MS = 80


def _format_ass_time(seconds: float) -> str:
    total_cs = max(0, int(round(float(seconds) * 100)))
    hours, remainder = divmod(total_cs, 360000)
    minutes, remainder = divmod(remainder, 6000)
    secs, centiseconds = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centiseconds:02d}"


def _clean_text(text: str) -> str:
    """Lowercase subtitle text and remove punctuation."""
    text = str(text).lower()
    text = "".join(
        ch for ch in text
        if not unicodedata.category(ch).startswith("P")
    )
    return " ".join(text.split())


def _escape(text: str) -> str:
    text = str(text)
    text = text.replace("\\", r"\\")
    text = text.replace("{", r"\{")
    text = text.replace("}", r"\}")
    text = text.replace("\n", " ")
    return text


def _split_phrases(text: str) -> List[List[str]]:
    words = _clean_text(text).split()
    if not words:
        return []

    phrases: List[List[str]] = []
    index = 0

    while index < len(words):
        remaining = len(words) - index
        take = min(SUBTITLE_MAX_WORDS, remaining)

        while take > 1:
            if len(" ".join(words[index:index + take])) <= SUBTITLE_MAX_LINE_CHARS:
                break
            take -= 1

        if take < SUBTITLE_MIN_WORDS and remaining >= SUBTITLE_MIN_WORDS:
            candidate = words[index:index + SUBTITLE_MIN_WORDS]
            if len(" ".join(candidate)) <= SUBTITLE_MAX_LINE_CHARS:
                take = SUBTITLE_MIN_WORDS

        phrases.append(words[index:index + take])
        index += take

    # Avoid a one-word tail when possible.
    if len(phrases) >= 2 and len(phrases[-1]) == 1:
        previous = phrases[-2]
        if len(previous) > SUBTITLE_MIN_WORDS:
            phrases[-1].insert(0, previous.pop())

    return phrases


def _make_ass(
    transcript: Dict,
    clip_start: float,
    clip_end: float,
    ass_path: str,
    video_width: int,
    video_height: int,
) -> str:
    """Generate fast, static, lowercase ASS subtitles."""
    font_size = max(
        SUBTITLE_FONT_SIZE_MIN,
        min(SUBTITLE_FONT_SIZE_MAX, int(OUTPUT_HEIGHT * 0.040)),
    )
    margin_lr = max(SUBTITLE_MARGIN_LR, int(OUTPUT_WIDTH * 0.085))
    margin_bottom = max(SUBTITLE_MARGIN_BOTTOM, int(OUTPUT_HEIGHT * 0.09))

    ass_lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        f"PlayResX: {OUTPUT_WIDTH}",
        f"PlayResY: {OUTPUT_HEIGHT}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        (
            "Style: Default,Arial,"
            f"{font_size},"
            "&H00FFFFFF,&H00FFFFFF,&H00101010,&HAA000000,"
            "-1,0,0,0,100,100,0,0,1,"
            f"{SUBTITLE_OUTLINE},{SUBTITLE_SHADOW},2,"
            f"{margin_lr},{margin_lr},{margin_bottom},1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    for segment in transcript.get("segments", []):
        try:
            seg_start = float(segment.get("start", 0))
            seg_end = float(segment.get("end", 0))
        except (TypeError, ValueError):
            continue

        start = max(seg_start, clip_start)
        end = min(seg_end, clip_end)
        if end <= start:
            continue

        phrases = _split_phrases(segment.get("text", ""))
        if not phrases:
            continue

        total_words = sum(len(phrase) for phrase in phrases)
        duration = max(0.01, end - start)
        elapsed = 0.0

        for phrase in phrases:
            phrase_duration = duration * len(phrase) / total_words
            local_start = max(0.0, start - clip_start + elapsed)
            local_end = min(
                clip_end - clip_start,
                start - clip_start + elapsed + phrase_duration,
            )
            if local_end <= local_start:
                continue

            fade_ms = min(
                SUBTITLE_FADE_MS,
                max(0, int((local_end - local_start) * 500)),
            )
            subtitle_text = _escape(" ".join(phrase))
            ass_lines.append(
                "Dialogue: 0,"
                f"{_format_ass_time(local_start)},"
                f"{_format_ass_time(local_end)},"
                "Default,,0,0,0,,"
                f"{{\\fad({fade_ms},{fade_ms})}}{subtitle_text}"
            )
            elapsed += phrase_duration

    Path(ass_path).write_text("\n".join(ass_lines), encoding="utf-8")
    return ass_path
