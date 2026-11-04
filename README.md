# Transcribator

Automatic transcription of audio and video files with [OpenAI Whisper](https://github.com/openai/whisper).

A single script, `transcribe.py`, handles both audio and video. It detects the file type by its
extension, so you can point it at a folder with a mix of lectures, voice messages and recordings and
it will transcribe everything it finds.

---

## Features

- Audio and video in one run. The type is detected automatically.
- Recursive folder scan, or a single file.
- The transcript is saved next to each source file, with a copy in a shared `transcripts/` folder.
- Files that already have a transcript are skipped.
- Timestamps `[HH:MM:SS --> HH:MM:SS]` are on by default.
- Optional language hint, which makes recognition faster.
- Tab completion for paths in interactive prompts.
- `merge_transcripts.py` merges all transcripts into a single file.

### Supported formats

| Type | Extensions |
|---|---|
| Audio | `.mp3` `.wav` `.flac` `.ogg` `.oga` `.opus` `.m4a` `.aac` `.wma` `.spx` |
| Video | `.mp4` `.m4v` `.mkv` `.mov` `.avi` `.wmv` `.flv` `.webm` `.mpg` `.mpeg` `.ts` `.3gp` |

Every file goes through the same pipeline: ffmpeg extracts the sound track into a temporary
16 kHz mono WAV, then Whisper transcribes it.

---

## Requirements

- [uv](https://docs.astral.sh/uv/). It installs the required Python by itself (3.13 by default, see `.python-version`).
- [ffmpeg](https://ffmpeg.org/download.html), installed and available in `PATH`. It is required for both audio and video.
- A CUDA-capable GPU is recommended for the `large-v3` model.

---

## Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd transcribator

# 2. Create the environment and install dependencies (versions are pinned in uv.lock)
uv sync
```

On Linux and Windows PyTorch is installed from the CUDA 12.8 index (`download.pytorch.org/whl/cu128`),
on macOS from PyPI. There is no need to activate `.venv` manually: run the scripts with `uv run`.

---

## Transcription: `transcribe.py`

```bash
# Interactive: asks for the path and whether to add timestamps
uv run transcribe.py

# A single file, audio or video
uv run transcribe.py lecture.mp4
uv run transcribe.py voice.ogg

# A whole folder, recursively, with both audio and video
uv run transcribe.py "C:\Users\me\Videos\Lectures"

# Set the language explicitly (faster than auto-detection)
uv run transcribe.py folder --language en

# Use a smaller model
uv run transcribe.py folder --model medium

# Print recognized segments while processing
uv run transcribe.py lecture.mp4 --verbose

# Plain text without timestamps
uv run transcribe.py lecture.mp4 --no-timestamps

# Overwrite existing transcripts
uv run transcribe.py folder --no-skip

# Top level of the folder only
uv run transcribe.py folder --no-recursive
```

### Output

When the target is a folder, each transcript is saved next to its source file and copied into
`<folder>/transcripts/`. Use `--output-dir` to pick another folder for the copies, or `--no-collect`
to skip copying. For a single file, the transcript is saved only next to it.

```
Lectures/
├── transcripts/                  <- all transcripts in one place
│   ├── lecture_01_transcript.txt
│   └── voice_note_transcript.txt
├── 2024/
│   ├── lecture_01.mp4
│   └── lecture_01_transcript.txt <- next to the video
└── 2025/
    ├── voice_note.ogg
    └── voice_note_transcript.txt <- next to the audio
```

### Example output with timestamps

```
[00:00:00 --> 00:00:05]  Good afternoon, today we are going to talk about machine learning.
[00:00:05 --> 00:00:12]  Let's start with the basic concepts and definitions.
[00:00:12 --> 00:00:20]  Machine learning is a subset of artificial intelligence...
```

### CLI arguments

| Argument | Short | Default | Description |
|---|---|---|---|
| `target` | | _(interactive)_ | Path to a file or folder |
| `--model` | `-m` | `large-v3` | Whisper model |
| `--language` | `-l` | _(auto)_ | Language of the recording (`ru`, `en`, ...) |
| `--recursive` | `-r` | on | Recursive folder scan |
| `--no-recursive` | | | Top level of the folder only |
| `--output-dir` | `-o` | `<folder>/transcripts` | Folder for transcript copies |
| `--no-collect` | | | Do not copy transcripts into a shared folder |
| `--verbose` | `-v` | off | Print segments while processing |
| `--no-timestamps` | | | Plain text without timestamps |
| `--no-skip` | | | Overwrite existing transcripts |

---

## Merging transcripts: `merge_transcripts.py`

Merges all `.txt` files from the `transcripts/` folder into a single file,
`transcripts/transcribe_all.txt`. Files are sorted by name, and each one gets a header with its file name.

```bash
# Interactive (asks for the path)
uv run merge_transcripts.py

# Pass the path as an argument
uv run merge_transcripts.py "C:\Users\me\Videos\Lectures"
```

Contents of `transcribe_all.txt`:

```
============================================================
📄 lecture_01_transcript.txt
============================================================
<transcript 1 text>

============================================================
📄 lecture_02_transcript.txt
============================================================
<transcript 2 text>
```

---

## Whisper models

`large-v3` is used by default. You can pick another one:

| Model | Size | Speed | Accuracy |
|--------|--------|----------|----------|
| `tiny` | 39 MB | ⚡⚡⚡⚡⚡ | ⭐ |
| `base` | 74 MB | ⚡⚡⚡⚡ | ⭐⭐ |
| `small` | 244 MB | ⚡⚡⚡ | ⭐⭐⭐ |
| `medium` | 769 MB | ⚡⚡ | ⭐⭐⭐⭐ |
| `turbo` | 809 MB | ⚡⚡⚡⚡ | ⭐⭐⭐⭐ |
| `large-v3` | 1.5 GB | ⚡ | ⭐⭐⭐⭐⭐ |

---

## Tech stack

- [openai-whisper](https://github.com/openai/whisper) for speech recognition
- [ffmpeg](https://ffmpeg.org/) for extracting audio from any audio or video file
- [PyTorch](https://pytorch.org/) + CUDA for GPU acceleration
