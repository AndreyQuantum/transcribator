# Transcribator

Automatic transcription of audio and video files with [OpenAI Whisper](https://github.com/openai/whisper).

A single command, `transcribator`, handles both audio and video. It detects the file type by its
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
- `merge-transcripts` merges all transcripts into a single file.

### Supported formats

| Type | Extensions |
|---|---|
| Audio | `.mp3` `.wav` `.flac` `.ogg` `.oga` `.opus` `.m4a` `.aac` `.wma` `.spx` |
| Video | `.mp4` `.m4v` `.mkv` `.mov` `.avi` `.wmv` `.flv` `.webm` `.mpg` `.mpeg` `.ts` `.3gp` |

Every file goes through the same pipeline: ffmpeg extracts the sound track into a temporary
16 kHz mono WAV, then Whisper transcribes it.

---

## Requirements

- Python 3.10 or newer.
- [ffmpeg](https://ffmpeg.org/download.html), installed and available in `PATH`. It is required for both audio and video.
- A CUDA-capable GPU is recommended for the `large-v3` model.

---

## Installation

Transcribator installs as a command-line tool and provides two commands: `transcribator` and
`merge-transcripts`.

### pipx

```bash
# Linux and Windows with an NVIDIA GPU: take PyTorch with CUDA 12.8
pipx install git+https://github.com/AndreyQuantum/transcribator.git     --pip-args="--extra-index-url https://download.pytorch.org/whl/cu128"

# macOS, or CPU only
pipx install git+https://github.com/AndreyQuantum/transcribator.git
```

Without the extra index, pip takes PyTorch from PyPI. On Windows that build is CPU-only, and
transcription will be much slower. To check which build you got:

```bash
pipx runpip transcribator show torch   # Version: 2.x.x+cu128 means CUDA
```

Upgrade and removal:

```bash
pipx upgrade transcribator --pip-args="--extra-index-url https://download.pytorch.org/whl/cu128"
pipx uninstall transcribator
```

### uv

`uv tool install` reads the PyTorch index from `pyproject.toml`, so on Linux and Windows it installs
the CUDA build without extra flags:

```bash
uv tool install git+https://github.com/AndreyQuantum/transcribator.git
```

### From source, for development

```bash
git clone https://github.com/AndreyQuantum/transcribator.git
cd transcribator
uv sync                       # versions are pinned in uv.lock
uv run transcribator --help
```

On Linux and Windows PyTorch comes from the CUDA 12.8 index (`download.pytorch.org/whl/cu128`),
on macOS from PyPI.

---

## Transcription: `transcribator`

```bash
# Interactive: asks for the path and whether to add timestamps
transcribator

# A single file, audio or video
transcribator lecture.mp4
transcribator voice.ogg

# A whole folder, recursively, with both audio and video
transcribator "C:\Users\me\Videos\Lectures"

# Set the language explicitly (faster than auto-detection)
transcribator folder --language en

# Use a smaller model
transcribator folder --model medium

# Print recognized segments while processing
transcribator lecture.mp4 --verbose

# Plain text without timestamps
transcribator lecture.mp4 --no-timestamps

# Overwrite existing transcripts
transcribator folder --no-skip

# Top level of the folder only
transcribator folder --no-recursive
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

## Merging transcripts: `merge-transcripts`

Merges all `.txt` files from the `transcripts/` folder into a single file,
`transcripts/transcribe_all.txt`. Files are sorted by name, and each one gets a header with its file name.

```bash
# Interactive (asks for the path)
merge-transcripts

# Pass the path as an argument
merge-transcripts "C:\Users\me\Videos\Lectures"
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
