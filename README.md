# Transcribator

Automatic transcription of audio and video files with [GigaAM](https://github.com/salute-developers/GigaAM) by Sber (MIT license).

A single command, `transcribator`, handles both audio and video. It detects the file type by its
extension, so you can point it at a folder with a mix of lectures, voice messages and recordings and
it will transcribe everything it finds.

---

## Features

- Audio and video in one run. The type is detected automatically.
- Recursive folder scan, or a single file.
- The transcript is saved next to each source file, with a copy in a shared `transcripts/` folder.
- Files that already have a transcript are skipped.
- Punctuated, capitalised output by default. `--raw` gives lowercase text without punctuation.
- Timestamps `[HH:MM:SS --> HH:MM:SS]` are on by default.
- If `--model` is omitted and `--language` names a language other than ru/en from the 21-language list,
  the multilingual model `multilingual_v2_rnnt` is selected automatically. The language is not detected
  from the audio: with the default `--language auto`, `v4_rnnt` is used.
- Tab completion for paths in interactive prompts.
- `merge-transcripts` merges all transcripts into a single file.

### Supported formats

| Type | Extensions |
|---|---|
| Audio | `.mp3` `.wav` `.flac` `.ogg` `.oga` `.opus` `.m4a` `.aac` `.wma` `.spx` |
| Video | `.mp4` `.m4v` `.mkv` `.mov` `.avi` `.wmv` `.flv` `.webm` `.mpg` `.mpeg` `.ts` `.3gp` |

Every file goes through the same pipeline: ffmpeg extracts the sound track into a temporary
16 kHz mono WAV, then GigaAM's own voice activity detector (VAD) splits the speech into segments of up
to 30 seconds, and each segment is recognised. Timestamps are per speech segment, and silence is skipped.
No Hugging Face token is needed.

---

## Requirements

- [uv](https://docs.astral.sh/uv/). It installs the required Python by itself.
- Python 3.10-3.13. GigaAM pins onnxruntime 1.23, which has no wheels for Python 3.14 and newer. uv picks or
  downloads a suitable Python on its own.
- [git](https://git-scm.com/), available in `PATH` at install time. `gigaam` is installed from its GitHub
  repository, pinned to a commit, because the release on PyPI (0.1.0) is outdated.
- [ffmpeg](https://ffmpeg.org/download.html), installed and available in `PATH`. It is required for both audio and video.
- An NVIDIA GPU with CUDA is recommended (Linux/Windows). On macOS it runs on the CPU.

### Model weights

The first run of each model downloads its weights to `~/.cache/gigaam`. The sizes of all models are in the
[GigaAM models](#gigaam-models) table; for example, `v4_ctc` is about 0.47 GB. On first use GigaAM also
downloads its VAD model (about 5 MB).

If a download fails with a network error, GigaAM deletes the partial file and retries up to 3 times.
On Ctrl+C it deletes the partial file and stops without retrying, so run the command again.
If the stream ends early without an error, the checksum check fails in the same run, and the message
names the incomplete file. Delete that file and run the command again.

---

## Installation

Transcribator installs as a command-line tool with two commands: `transcribator` and
`merge-transcripts`.

```bash
uv tool install git+https://github.com/AndreyQuantum/transcribator.git
```

uv reads the `gigaam` source from `[tool.uv.sources]` in `pyproject.toml`. The PyTorch index is defined in
`[[tool.uv.index]]` and mapped to `torch` and `torchaudio` in `[tool.uv.sources]`. On Linux and Windows
this is the CUDA 12.8 build (`download.pytorch.org/whl/cu128`); on macOS it is the regular build from PyPI.

Upgrade and removal:

```bash
uv tool upgrade transcribator
uv tool uninstall transcribator
```

If the commands are not found after installation, run `uv tool update-shell` and restart the terminal.

Only uv is supported for installation. pip and pipx ignore `[tool.uv.sources]` and `[[tool.uv.index]]`.
They would try the outdated `gigaam` 0.1.0 from PyPI, which requires `torch<=2.5.1`. That conflicts with
the `torch>=2.11` this project needs, so the installation fails. On Windows they would also pick a
CPU-only torch.

### Troubleshooting

On Windows, if the imports fail with missing `torch` or `omegaconf` modules after installation, reinstall
with `UV_LINK_MODE=copy`. For a development checkout run `uv sync --reinstall --link-mode copy`. For an
installed tool, set `UV_LINK_MODE=copy` before `uv tool install`.

### From source, for development

```bash
git clone https://github.com/AndreyQuantum/transcribator.git
cd transcribator
uv sync                       # versions are pinned in uv.lock
uv run transcribator --help
```

On Linux and Windows PyTorch comes from the CUDA 12.8 index defined in `[[tool.uv.index]]`
(`download.pytorch.org/whl/cu128`) and mapped to `torch` and `torchaudio` in `[tool.uv.sources]`.
On macOS it comes from PyPI.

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

# Kazakh: the multilingual model is selected automatically
transcribator interview.mp3 --language kk

# Explicit model, and a lowercase transcript without punctuation
transcribator folder --model multilingual_v2_rnnt --raw

# Run the model on the CPU
transcribator lecture.mp4 --device cpu

# Print recognized segments after each file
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
[00:00:00 --> 00:00:29]  Вечерня отошла давно, Но в кельях тихо и темно ...
[00:00:29 --> 00:00:39]  И мрачно дремлет в вышине Старинный свод ...
[00:00:39 --> 00:00:46]  И шёпот их как глас из гроба, ...
```

Each line is one speech segment (up to 30 seconds), not one sentence. With `--no-timestamps` the
same segments are written one per line without the time codes.

### CLI arguments

| Argument | Short | Default | Description |
|---|---|---|---|
| `target` | | _(interactive)_ | Path to a file or folder |
| `--model` | `-m` | _(see description)_ | GigaAM model: `v4_rnnt`, `v4_ctc`, `multilingual_v2_rnnt`, `v3_e2e_rnnt` (see [GigaAM models](#gigaam-models)). If omitted, `v4_rnnt` is used, or `multilingual_v2_rnnt` when `--language` names a language other than ru/en from the 21-language list. If an explicit `--model` does not support the `--language` value, it is an error |
| `--language` | `-l` | `auto` | Language of the recording: one code (`ru`, `en`, one of the 21 multilingual languages, or `kz` as an alias of `kk`) or `auto`. Only `multilingual_v2_rnnt` receives the language value (a single code, a mix such as `ru-en`, or `auto`). The `v4_*` and `v3_e2e_rnnt` models are not conditioned on the language: the flag only validates the code and picks the model. `v3_e2e_rnnt` accepts only `ru` |
| `--raw` | | off | Lowercase text without punctuation, taken from the raw output head. Not available with `v3_e2e_rnnt` |
| `--device` | | `auto` | `auto` (CUDA if available), `cuda` or `cpu` |
| `--recursive` | `-r` | on | Recursive folder scan |
| `--no-recursive` | | | Top level of the folder only |
| `--output-dir` | `-o` | `<folder>/transcripts` | Folder for transcript copies |
| `--no-collect` | | | Do not copy transcripts into a shared folder |
| `--verbose` | `-v` | off | Print segments after each file is processed |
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

## GigaAM models

`v4_rnnt` is used by default. Its weights are about 0.5 GB and it runs on both GPU and CPU.

| Model | Languages | Params | Weights | Notes |
|---|---|---|---|---|
| `v4_rnnt` | ru, en | 238M | ~0.5 GB | Default. Good accuracy for Russian and English |
| `v4_ctc` | ru, en | 234M | ~0.47 GB | Slightly less accurate than `v4_rnnt` |
| `multilingual_v2_rnnt` | 21 languages: ru, en, kk, ky, uz, be, fr, es, ba, ka, hy, ro, tk, az, tg, de, it, nl, pl, pt, tt | 774M | ~1.6 GB | Best accuracy. Needs more VRAM. Selected automatically for languages other than ru/en when `--model` is omitted |
| `v3_e2e_rnnt` | ru | 222M | ~0.45 GB | Previous generation. Punctuated output only, no `--raw` |

Word error rate (WER, %) from GigaAM's own evaluation
([`evaluation.md`](https://github.com/salute-developers/GigaAM/blob/main/evaluation.md)), lower is better:

| Model | Russian average (9 test sets) | Education set |
|---|---|---|
| `multilingual_v2_rnnt` | 5.57 | 5.93 |
| `v4_rnnt` | 5.99 | 6.80 |
| `v4_ctc` | 6.33 | 7.04 |
| Whisper large-v3 (for comparison) | 16.01 | 15.72 |

Speed: on an RTX 5070 Ti, recognising a 1-hour WAV takes 6-10 seconds with `v4_rnnt` (measured on a
looped test clip), plus the ffmpeg extraction. The first run also downloads the weights and loads the
model and the VAD.

---

## Tech stack

- [GigaAM](https://github.com/salute-developers/GigaAM) by Sber (MIT license) for speech recognition
- GigaAM's native VAD for splitting long recordings into speech segments. No Hugging Face token is needed
- [ffmpeg](https://ffmpeg.org/) for extracting audio from any audio or video file
- [PyTorch](https://pytorch.org/) + CUDA for GPU acceleration
