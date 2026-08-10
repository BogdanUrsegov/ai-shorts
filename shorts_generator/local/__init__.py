"""Local-mode backends — no MuAPI calls, runs on your machine.

Used when the pipeline is invoked with mode="local". Requires the optional
deps in requirements-local.txt (yt-dlp, faster-whisper, openai, google-genai,
opencv, moviepy) plus an LLM API key for highlight ranking.
"""

# Keep the existing clipper implementation intact while replacing only its
# subtitle renderer for local mode. This lets the dynamic renderer use the
# word-level timestamps produced by faster-whisper without changing the video
# reframing/cropping code.
from . import clipper as _clipper
from .dynamic_subtitles import _make_ass as _dynamic_make_ass

_clipper._make_ass = _dynamic_make_ass
