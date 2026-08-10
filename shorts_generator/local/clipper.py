"""Local clipping with smooth face-aware vertical reframing and subtitles.

Pipeline:
1. Cut a highlight with ffmpeg.
2. Analyse frames with OpenCV.
3. Detect faces periodically instead of every frame.
4. Smooth the crop position with velocity limiting.
5. Render a normalized vertical video.
6. Generate ASS subtitles from the existing Whisper transcript.
7. Burn subtitles into the final video.

No additional LLM requests are required.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ..config import LOCAL_OUTPUT_DIR


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

Point = Tuple[float, float]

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

FACE_DETECTION_FPS = 6.0
FACE_LOST_CENTER_AFTER_SECONDS = 2.5

TRACKING_RESPONSIVENESS = 3.0
TRACKING_ACCELERATION = 5.0
TRACKING_MAX_SPEED_X = 420.0
TRACKING_MAX_SPEED_Y = 300.0


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------

def _ratio(aspect_ratio: str) -> float:
    """Parse an aspect ratio such as ``9:16`` into a float."""
    try:
        width, height = aspect_ratio.split(":", 1)
        width = float(width)
        height = float(height)

        if width <= 0 or height <= 0:
            raise ValueError

        return width / height
    except (TypeError, ValueError):
        return 9.0 / 16.0


def _run(cmd: List[str]) -> None:
    """Run a command and raise on failure."""
    subprocess.run(cmd, check=True)


def _safe_remove(path: Optional[str]) -> None:
    """Remove a file if it exists, ignoring a missing path."""
    if not path:
        return

    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _probe_video(path: str) -> VideoInfo:
    """Read basic video information with OpenCV."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "opencv-python is required for --mode local.\n"
            "Install it with:\n"
            "pip install opencv-python"
        ) from exc

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    finally:
        cap.release()

    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid source video dimensions: {path}")

    return VideoInfo(width=width, height=height, fps=fps)


# ---------------------------------------------------------------------------
# Cutting
# ---------------------------------------------------------------------------

def _cut_subclip(
    source_path: str,
    start: float,
    end: float,
    out_path: str,
) -> str:
    """Cut a highlight while keeping its audio."""
    if end <= start:
        raise ValueError(f"Invalid clip range: start={start}, end={end}")

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.3f}",
        "-to",
        f"{end:.3f}",
        "-i",
        source_path,
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        out_path,
    ]

    _run(cmd)
    return out_path


# ---------------------------------------------------------------------------
# Subtitle generation
# ---------------------------------------------------------------------------

def _ass_escape(text: str) -> str:
    """Escape text for ASS subtitle syntax."""
    text = str(text)
    text = text.replace("\\", r"\\")
    text = text.replace("{", r"\{")
    text = text.replace("}", r"\}")
    text = text.replace("\n", r"\N")
    return text


def _format_ass_time(seconds: float) -> str:
    """Convert seconds to ASS ``H:MM:SS.cc`` format."""
    total_centiseconds = max(0, int(round(float(seconds) * 100)))

    hours, remainder = divmod(total_centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    secs, centiseconds = divmod(remainder, 100)

    return f"{hours}:{minutes:02d}:{secs:02d}.{centiseconds:02d}"


def _split_subtitle_lines(
    words: List[str],
    max_chars: int = SUBTITLE_MAX_LINE_CHARS,
) -> List[str]:
    """Split a short subtitle phrase into one or two safe visual lines."""
    if not words:
        return []

    lines: List[str] = []
    current: List[str] = []
    current_len = 0

    for word in words:
        additional = len(word) if not current else len(word) + 1

        if current and current_len + additional > max_chars:
            lines.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += additional

    if current:
        lines.append(" ".join(current))

    if len(lines) <= 2:
        return lines

    # Rebalance the phrase into two lines if possible.
    best_split = len(words) // 2
    best_score = float("inf")

    for index in range(1, len(words)):
        first = " ".join(words[:index])
        second = " ".join(words[index:])

        if len(first) <= max_chars and len(second) <= max_chars:
            score = abs(len(first) - len(second))
            if score < best_score:
                best_split = index
                best_score = score

    return [
        " ".join(words[:best_split]),
        " ".join(words[best_split:]),
    ]


def _split_subtitle_phrases(
    text: str,
    min_words: int = SUBTITLE_MIN_WORDS,
    max_words: int = SUBTITLE_MAX_WORDS,
) -> List[List[str]]:
    """Split transcript text into short 3–4 word subtitle phrases."""
    text = " ".join(str(text).split()).strip()
    if not text:
        return []

    words = text.split()
    if len(words) <= max_words:
        return [words]

    phrases: List[List[str]] = []
    index = 0

    while index < len(words):
        remaining = len(words) - index

        if remaining <= max_words:
            if remaining < min_words and phrases:
                previous = phrases.pop()
                combined = previous + words[index:]

                if len(combined) <= max_words:
                    phrases.append(combined)
                else:
                    split_at = len(combined) // 2
                    phrases.append(combined[:split_at])
                    phrases.append(combined[split_at:])
                break

            phrases.append(words[index:])
            break

        take = max_words

        # Prefer a natural punctuation boundary within the 4–5 word window.
        search_start = index + min_words - 1
        search_end = min(index + max_words, len(words))

        punctuation_index = None
        for candidate in range(search_start, search_end):
            if words[candidate][-1:] in ".!?;:,":
                punctuation_index = candidate
                break

        if punctuation_index is not None:
            take = punctuation_index - index + 1

        phrases.append(words[index:index + take])
        index += take

    # Avoid a final 1–3 word subtitle when possible.
    if len(phrases) >= 2 and len(phrases[-1]) < min_words:
        tail = phrases[-1]
        previous = phrases[-2]

        while len(tail) < min_words and len(previous) > min_words:
            tail.insert(0, previous.pop())

    return phrases


def _make_ass(
    transcript: Dict,
    clip_start: float,
    clip_end: float,
    ass_path: str,
    video_width: int,
    video_height: int,
) -> str:
    """Generate large, short, readable ASS subtitle phrases."""
    # PlayRes is fixed to the final vertical canvas, so subtitle sizing is
    # predictable regardless of the source video's resolution.
    font_size = max(
        SUBTITLE_FONT_SIZE_MIN,
        min(SUBTITLE_FONT_SIZE_MAX, int(OUTPUT_HEIGHT * 0.040)),
    )

    # Keep text safely inside the 1080px-wide vertical canvas.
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
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, "
            "SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
            "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, "
            "MarginV, Encoding"
        ),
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
        (
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
            "MarginV, Effect, Text"
        ),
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

        text = str(segment.get("text", "")).strip()
        if not text:
            continue

        phrases = _split_subtitle_phrases(text)
        if not phrases:
            continue

        # Whisper segments do not necessarily have word-level timestamps.
        # Distribute the segment duration proportionally by word count so the
        # short phrases appear sequentially instead of all at once.
        #
        # IMPORTANT: subtitle slots are strictly adjacent. The next phrase
        # starts exactly when the previous phrase ends, so the fade-out of the
        # old phrase finishes before the next one appears. There is deliberately
        # no overlap between subtitle events.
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

            lines = _split_subtitle_lines(phrase)
            subtitle_text = r"\N".join(
                _ass_escape(line) for line in lines[:2]
            )

            # ASS override tags MUST be inside { }. Otherwise libass renders
            # the tag itself as visible text. Keep the tag outside the escaped
            # subtitle text so _ass_escape() cannot turn the backslash into\
            # literal text.
            fade_ms = min(
                SUBTITLE_FADE_MS,
                max(0, int((local_end - local_start) * 500)),
            )
            ass_tag = f"{{\\fad({fade_ms},{fade_ms})}}"

            ass_lines.append(
                "Dialogue: 0,"
                f"{_format_ass_time(local_start)},"
                f"{_format_ass_time(local_end)},"
                "Default,,0,0,0,,"
                f"{ass_tag}{subtitle_text}"
            )

            elapsed += phrase_duration

    with open(ass_path, "w", encoding="utf-8") as file:
        file.write("\n".join(ass_lines))

    return ass_path


# ---------------------------------------------------------------------------
# Face tracking
# ---------------------------------------------------------------------------

def _detect_face_center(
    face_cascade,
    gray,
    previous_center: Optional[Point],
) -> Optional[Point]:
    """Detect faces and choose the most likely continuation."""
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=5,
        minSize=(45, 45),
    )

    if len(faces) == 0:
        return None

    candidates = [
        {
            "cx": x + w / 2.0,
            "cy": y + h / 2.0,
            "area": float(w * h),
        }
        for x, y, w, h in faces
    ]

    if previous_center is None:
        best = max(candidates, key=lambda item: item["area"])
        return best["cx"], best["cy"]

    px, py = previous_center

    def score(candidate: Dict[str, float]) -> float:
        dx = candidate["cx"] - px
        dy = candidate["cy"] - py
        distance = (dx * dx + dy * dy) ** 0.5
        area_bonus = min(candidate["area"] ** 0.5, 250.0)
        return distance - area_bonus * 0.15

    best = min(candidates, key=score)
    return best["cx"], best["cy"]


def _smooth_position(
    current: Point,
    target: Point,
    velocity: Point,
    dt: float,
) -> Tuple[Point, Point]:
    """Move toward the target while limiting camera acceleration and speed."""
    cx, cy = current
    tx, ty = target
    vx, vy = velocity

    desired_vx = (tx - cx) * TRACKING_RESPONSIVENESS
    desired_vy = (ty - cy) * TRACKING_RESPONSIVENESS

    desired_vx = max(
        -TRACKING_MAX_SPEED_X,
        min(TRACKING_MAX_SPEED_X, desired_vx),
    )
    desired_vy = max(
        -TRACKING_MAX_SPEED_Y,
        min(TRACKING_MAX_SPEED_Y, desired_vy),
    )

    blend = min(1.0, TRACKING_ACCELERATION * dt)
    vx += (desired_vx - vx) * blend
    vy += (desired_vy - vy) * blend

    return (
        (cx + vx * dt, cy + vy * dt),
        (vx, vy),
    )


# ---------------------------------------------------------------------------
# Video reframing
# ---------------------------------------------------------------------------

def _calculate_crop(
    src_w: int,
    src_h: int,
    target_ratio: float,
) -> Tuple[int, int]:
    """Calculate the largest even crop matching the requested aspect ratio."""
    if target_ratio < src_w / src_h:
        crop_h = src_h
        crop_w = int(crop_h * target_ratio)
    else:
        crop_w = src_w
        crop_h = int(crop_w / target_ratio)

    crop_w = max(2, crop_w - crop_w % 2)
    crop_h = max(2, crop_h - crop_h % 2)

    return crop_w, crop_h


def _build_ass_filter(ass_path: str) -> str:
    """Build an ffmpeg ASS filter path with platform-safe escaping."""
    escaped = (
        str(Path(ass_path).resolve())
        .replace("\\", "/")
        .replace(":", r"\:")
        .replace("'", r"\'")
    )
    return f"ass='{escaped}'"


def _reframe_vertical(
    in_path: str,
    out_path: str,
    aspect_ratio: str,
    ass_path: Optional[str] = None,
) -> str:
    """Reframe a video smoothly and optionally burn subtitles."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "opencv-python is required for --mode local.\n"
            "Install it with:\n"
            "pip install opencv-python"
        ) from exc

    target_ratio = _ratio(aspect_ratio)
    info = _probe_video(in_path)
    crop_w, crop_h = _calculate_crop(
        info.width,
        info.height,
        target_ratio,
    )

    cascade_path = os.path.join(
        cv2.data.haarcascades,
        "haarcascade_frontalface_default.xml",
    )
    face_cascade = cv2.CascadeClassifier(cascade_path)

    if face_cascade.empty():
        raise RuntimeError(f"Could not load Haar cascade: {cascade_path}")

    silent_path = f"{out_path}.silent.mp4"

    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {in_path}")

    writer = cv2.VideoWriter(
        silent_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        info.fps,
        (crop_w, crop_h),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create intermediate video")

    current: Point = (info.width / 2.0, info.height / 2.0)
    velocity: Point = (0.0, 0.0)
    last_detection: Optional[Point] = None

    frame_index = 0
    detection_interval = max(1, int(info.fps / FACE_DETECTION_FPS))
    lost_frames = 0
    dt = 1.0 / info.fps

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_index += 1

            if frame_index % detection_interval == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                detect_scale = (
                    1280.0 / info.width if info.width > 1280 else 1.0
                )

                if detect_scale != 1.0:
                    small_gray = cv2.resize(
                        gray,
                        None,
                        fx=detect_scale,
                        fy=detect_scale,
                    )
                else:
                    small_gray = gray

                previous_small = None
                if last_detection is not None:
                    previous_small = (
                        last_detection[0] * detect_scale,
                        last_detection[1] * detect_scale,
                    )

                detected = _detect_face_center(
                    face_cascade,
                    small_gray,
                    previous_small,
                )

                if detected is not None:
                    if detect_scale != 1.0:
                        detected = (
                            detected[0] / detect_scale,
                            detected[1] / detect_scale,
                        )

                    last_detection = detected
                    lost_frames = 0
                else:
                    lost_frames += detection_interval

            target = last_detection or (
                info.width / 2.0,
                info.height / 2.0,
            )

            if lost_frames > int(info.fps * FACE_LOST_CENTER_AFTER_SECONDS):
                target = (info.width / 2.0, info.height / 2.0)

            current, velocity = _smooth_position(
                current,
                target,
                velocity,
                dt,
            )

            cx, cy = current

            x0 = int(cx - crop_w / 2)
            y0 = int(cy - crop_h / 2)

            x0 = max(0, min(info.width - crop_w, x0))
            y0 = max(0, min(info.height - crop_h, y0))

            cropped = frame[
                y0:y0 + crop_h,
                x0:x0 + crop_w,
            ]

            if cropped.shape[1] != crop_w or cropped.shape[0] != crop_h:
                continue

            writer.write(cropped)
    finally:
        cap.release()
        writer.release()

    # Final encoding also normalizes the output to 1080x1920.
    # This avoids producing different output resolutions for different sources.
    filter_parts = [
        f"scale={OUTPUT_WIDTH}:{OUTPUT_HEIGHT}:"
        "force_original_aspect_ratio=decrease",
        f"pad={OUTPUT_WIDTH}:{OUTPUT_HEIGHT}:(ow-iw)/2:(oh-ih)/2",
    ]

    if ass_path and os.path.exists(ass_path):
        filter_parts.append(_build_ass_filter(ass_path))

    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        silent_path,
        "-i",
        in_path,
        "-vf",
        ",".join(filter_parts),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        "-movflags",
        "+faststart",
        out_path,
    ]

    try:
        _run(cmd)
    finally:
        _safe_remove(silent_path)

    return out_path


# ---------------------------------------------------------------------------
# One clip
# ---------------------------------------------------------------------------

def crop_clip_local(
    source_path: str,
    start_time: float,
    end_time: float,
    aspect_ratio: str,
    out_path: str,
    transcript: Optional[Dict] = None,
) -> str:
    """Cut, smoothly reframe, subtitle, and encode one clip."""
    cut_path = f"{out_path}.cut.mp4"
    ass_path: Optional[str] = f"{out_path}.ass" if transcript else None

    try:
        _cut_subclip(
            source_path,
            start_time,
            end_time,
            cut_path,
        )

        if transcript and ass_path:
            video_info = _probe_video(cut_path)

            _make_ass(
                transcript=transcript,
                clip_start=start_time,
                clip_end=end_time,
                ass_path=ass_path,
                video_width=video_info.width,
                video_height=video_info.height,
            )

        _reframe_vertical(
            in_path=cut_path,
            out_path=out_path,
            aspect_ratio=aspect_ratio,
            ass_path=ass_path,
        )

        return out_path
    finally:
        _safe_remove(cut_path)
        _safe_remove(ass_path)


# ---------------------------------------------------------------------------
# All highlights
# ---------------------------------------------------------------------------

def crop_highlights_local(
    source_path: str,
    highlights: List[Dict],
    aspect_ratio: str = "9:16",
    out_dir: Optional[str] = None,
    transcript: Optional[Dict] = None,
) -> List[Dict]:
    """Render all selected highlights."""
    out_dir = out_dir or LOCAL_OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    results: List[Dict] = []

    for index, highlight in enumerate(highlights, 1):
        out_path = os.path.join(out_dir, f"short_{index:02d}.mp4")

        print(
            f"[clip/local] {index}/{len(highlights)}: "
            f"{highlight.get('title', '(untitled)')}",
            flush=True,
        )

        try:
            crop_clip_local(
                source_path=source_path,
                start_time=float(highlight["start_time"]),
                end_time=float(highlight["end_time"]),
                aspect_ratio=aspect_ratio,
                out_path=out_path,
                transcript=transcript,
            )

            results.append(
                {
                    **highlight,
                    "clip_url": out_path,
                }
            )
        except Exception as exc:
            print(
                f"[clip/local] {index} failed: {exc}",
                flush=True,
            )

            results.append(
                {
                    **highlight,
                    "clip_url": None,
                    "error": str(exc),
                }
            )

    return results