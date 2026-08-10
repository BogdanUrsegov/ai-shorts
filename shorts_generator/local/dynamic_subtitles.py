"""Dynamic ASS subtitles for local mode.

Uses faster-whisper word timestamps when available. Each subtitle phrase stays
on screen as a single line with at most four words; the currently spoken word
gets a short vertical bounce animation.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Dict, List, Optional

from ..config import LOCAL_OUTPUT_DIR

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

# Animation: slight vertical scale-up around the baseline, then return.
BOUNCE_UP_MS = 75
BOUNCE_DOWN_MS = 120
BOUNCE_SCALE_X = 104
BOUNCE_SCALE_Y = 112


def _format_ass_time(seconds: float) -> str:
    total_cs = max(0, int(round(float(seconds) * 100)))
    hours, remainder = divmod(total_cs, 360000)
    minutes, remainder = divmod(remainder, 6000)
    secs, centiseconds = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centiseconds:02d}"


def _clean_word(text: str) -> str:
    """Lowercase a word and remove Unicode punctuation only."""
    return "".join(
        ch for ch in str(text).lower()
        if not unicodedata.category(ch).startswith("P")
    ).strip()


def _clean_text(text: str) -> str:
    return " ".join(
        _clean_word(word)
        for word in str(text).split()
        if _clean_word(word)
    )


def _escape(text: str) -> str:
    text = str(text)
    text = text.replace("\\", r"\\")
    text = text.replace("{", r"\{")
    text = text.replace("}", r"\}")
    text = text.replace("\n", " ")
    return text


def _word_items(segment: Dict) -> List[Dict]:
    """Return clean word-level timestamps belonging to a segment."""
    result: List[Dict] = []
    for item in segment.get("words", []) or []:
        word = _clean_word(item.get("word", ""))
        if not word:
            continue
        try:
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if end <= start:
            continue
        result.append({"word": word, "start": start, "end": end})
    return result


def _fallback_words(segment: Dict) -> List[Dict]:
    """Create approximate word timings for old transcripts without words."""
    try:
        start = float(segment.get("start", 0))
        end = float(segment.get("end", 0))
    except (TypeError, ValueError):
        return []

    words = _clean_text(segment.get("text", "")).split()
    if not words or end <= start:
        return []

    duration = end - start
    step = duration / len(words)
    return [
        {
            "word": word,
            "start": start + index * step,
            "end": start + (index + 1) * step,
        }
        for index, word in enumerate(words)
    ]


def _group_words(words: List[Dict]) -> List[List[Dict]]:
    groups: List[List[Dict]] = []
    index = 0

    while index < len(words):
        take = min(SUBTITLE_MAX_WORDS, len(words) - index)

        while take > 1:
            candidate = words[index:index + take]
            if len(" ".join(item["word"] for item in candidate)) <= SUBTITLE_MAX_LINE_CHARS:
                break
            take -= 1

        if take < SUBTITLE_MIN_WORDS and len(words) - index >= SUBTITLE_MIN_WORDS:
            candidate = words[index:index + SUBTITLE_MIN_WORDS]
            if len(" ".join(item["word"] for item in candidate)) <= SUBTITLE_MAX_LINE_CHARS:
                take = SUBTITLE_MIN_WORDS

        groups.append(words[index:index + take])
        index += take

    # Avoid a one-word tail when the preceding phrase can give it one word.
    if len(groups) >= 2 and len(groups[-1]) == 1 and len(groups[-2]) > SUBTITLE_MIN_WORDS:
        groups[-1].insert(0, groups[-2].pop())

    return groups


def _active_word_tag(relative_start_ms: int) -> str:
    up_end = relative_start_ms + BOUNCE_UP_MS
    down_end = up_end + BOUNCE_DOWN_MS
    return (
        "{"
        f"\\t({relative_start_ms},{up_end},"
        f"\\fscx{BOUNCE_SCALE_X}\\fscy{BOUNCE_SCALE_Y})"
        f"\\t({up_end},{down_end},\\fscx100\\fscy100)"
        "}"
    )


def _make_ass(
    transcript: Dict,
    clip_start: float,
    clip_end: float,
    ass_path: str,
    video_width: int,
    video_height: int,
) -> str:
    """Generate lowercase, short, word-timed ASS subtitles with bounce."""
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

        if seg_end <= clip_start or seg_start >= clip_end:
            continue

        words = _word_items(segment) or _fallback_words(segment)
        words = [
            word for word in words
            if word["end"] > clip_start and word["start"] < clip_end
        ]
        if not words:
            continue

        groups = _group_words(words)
        for group_index, group in enumerate(groups):
            if not group:
                continue

            phrase_start = max(clip_start, group[0]["start"])
            phrase_end = min(clip_end, group[-1]["end"])
            if phrase_end <= phrase_start:
                continue

            event_duration_ms = max(1, int(round((phrase_end - phrase_start) * 1000)))
            fade_ms = min(SUBTITLE_FADE_MS, max(0, event_duration_ms // 2))

            pieces: List[str] = []
            for word_index, word in enumerate(group):
                word_start = max(phrase_start, word["start"])
                relative_ms = max(
                    0,
                    int(round((word_start - phrase_start) * 1000)),
                )
                pieces.append(
                    f"{_active_word_tag(relative_ms)}{_escape(word['word'])}"
                )
                if word_index != len(group) - 1:
                    pieces.append(" ")

            text = "".join(pieces)
            local_start = phrase_start - clip_start
            local_end = phrase_end - clip_start
            ass_lines.append(
                "Dialogue: 0,"
                f"{_format_ass_time(local_start)},"
                f"{_format_ass_time(local_end)},"
                "Default,,0,0,0,,"
                f"{{\\fad({fade_ms},{fade_ms})}}{text}"
            )

    Path(ass_path).write_text("\n".join(ass_lines), encoding="utf-8")
    return ass_path
