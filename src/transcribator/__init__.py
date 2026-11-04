"""Audio and video transcription with OpenAI Whisper."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("transcribator")
except PackageNotFoundError:
    __version__ = "0.0.0"


def setup_console() -> None:
    """Make stdout/stderr UTF-8 so emoji and Cyrillic survive pipes on Windows."""
    import sys

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
