"""
transcribator.transcribe
------------------------
Audio and video transcription with OpenAI Whisper.
The file type (audio or video) is detected by its extension. ffmpeg extracts
the sound track of any file into a temporary 16 kHz mono WAV, so audio and
video go through the same pipeline after that.

Usage:
    # Single file (audio or video)
    transcribator path/to/file.mp4

    # Folder: finds both audio and video recursively
    transcribator path/to/folder

    # Choose model and language
    transcribator path/to/folder --model medium --language ru
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import whisper

from . import setup_console
from .path_input import input_path

AUDIO_EXTENSIONS = {
    ".ogg", ".oga", ".opus", ".mp3", ".wav", ".flac",
    ".m4a", ".aac", ".wma", ".spx",
}
VIDEO_EXTENSIONS = {
    ".mp4", ".m4v", ".mkv", ".mov", ".avi", ".wmv",
    ".flv", ".webm", ".mpg", ".mpeg", ".ts", ".3gp",
}
SUPPORTED_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS

TRANSCRIPT_SUFFIX = "_transcript"
DEFAULT_COLLECT_DIR = "transcripts"


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def media_kind(path: Path) -> str | None:
    """Return 'audio', 'video', or None if the format is not supported."""
    ext = path.suffix.lower()
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    if ext in VIDEO_EXTENSIONS:
        return "video"
    return None


def find_media_files(root: Path, recursive: bool = True) -> list[Path]:
    """Find all audio and video files with supported extensions."""
    candidates = root.rglob("*") if recursive else root.glob("*")
    return sorted(p for p in candidates if p.is_file() and media_kind(p))


def ensure_ffmpeg() -> bool:
    """Check that ffmpeg is available in PATH."""
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def extract_audio(src: Path, dst: Path) -> None:
    """Extract the sound track of an audio or video file into a 16 kHz mono WAV."""
    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(src),
            "-vn",                # Drop the video stream
            "-ar", "16000",       # 16 kHz, the sample rate Whisper works with
            "-ac", "1",           # Mono
            "-f", "wav",
            str(dst),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        tail = result.stderr.decode(errors="replace").strip().splitlines()[-3:]
        raise RuntimeError("ffmpeg не смог извлечь звук:\n    " + "\n    ".join(tail))


# ─────────────────────────────────────────────────────────────────────────────
# Timestamp formatting
# ─────────────────────────────────────────────────────────────────────────────

def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS."""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def format_segments(segments: list[dict]) -> str:
    """Format Whisper segments as text with timestamps."""
    lines = []
    for seg in segments:
        start = format_timestamp(seg["start"])
        end = format_timestamp(seg["end"])
        text = seg["text"].strip()
        lines.append(f"[{start} --> {end}]  {text}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Transcription
# ─────────────────────────────────────────────────────────────────────────────

def transcribe_file(
    media_path: Path,
    model: whisper.Whisper,
    language: str | None = None,
    verbose: bool = False,
    timestamps: bool = True,
) -> str:
    """Transcribe a single audio or video file and return the text."""
    with tempfile.TemporaryDirectory(prefix="transcribe_") as tmp:
        wav_path = Path(tmp) / "audio.wav"

        kind = "видео" if media_kind(media_path) == "video" else "аудио"
        print(f"  [1/2] Извлечение звука ({kind}, {media_path.suffix.lower()}) ...")
        extract_audio(media_path, wav_path)

        print("  [2/2] Распознавание речи (это может занять время) ...")
        result = model.transcribe(str(wav_path), language=language, verbose=verbose)

    if timestamps:
        return format_segments(result["segments"])
    return result["text"].strip()


def transcript_path_for(media_path: Path) -> Path:
    return media_path.parent / f"{media_path.stem}{TRANSCRIPT_SUFFIX}.txt"


def save_transcript(text: str, media_path: Path, output_dir: Path | None) -> Path:
    """Save the transcript next to the source file and copy it to output_dir if given."""
    local_path = transcript_path_for(media_path)
    local_path.write_text(text, encoding="utf-8")
    print(f"  ✓ Сохранён: {local_path}")

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        global_path = output_dir / local_path.name
        shutil.copy2(local_path, global_path)
        print(f"  ✓ Копия:    {global_path}")

    return local_path


# ─────────────────────────────────────────────────────────────────────────────
# Main logic
# ─────────────────────────────────────────────────────────────────────────────

def run(
    target: str,
    model_name: str = "large-v3",
    language: str | None = None,
    recursive: bool = True,
    output_dir: str | None = None,
    collect: bool = True,
    verbose: bool = False,
    skip_existing: bool = True,
    timestamps: bool = True,
) -> None:
    target_path = Path(target.strip().strip('"')).expanduser()

    # Build the list of files
    if target_path.is_file():
        if media_kind(target_path) is None:
            print(f"Ошибка: неподдерживаемый формат «{target_path.suffix}»")
            print(f"Поддерживаются: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
            sys.exit(1)
        media_files = [target_path]
    elif target_path.is_dir():
        media_files = find_media_files(target_path, recursive=recursive)
        if not media_files:
            print(f"Аудио- и видеофайлы не найдены в «{target_path}»")
            print(f"Поддерживаемые форматы: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
            return
    else:
        print(f"Ошибка: путь не существует — {target_path}")
        sys.exit(1)

    if not ensure_ffmpeg():
        print(
            "Ошибка: ffmpeg не найден в PATH. Он нужен и для аудио, и для видео.\n"
            "Установите ffmpeg: https://ffmpeg.org/download.html"
        )
        sys.exit(1)

    # Shared folder for transcript copies
    if output_dir:
        out_dir = Path(output_dir).expanduser()
    elif collect and target_path.is_dir():
        out_dir = target_path / DEFAULT_COLLECT_DIR
    else:
        out_dir = None

    audio_count = sum(1 for f in media_files if media_kind(f) == "audio")
    video_count = len(media_files) - audio_count
    print(f"\nНайдено файлов: {len(media_files)} (аудио: {audio_count}, видео: {video_count})")
    for f in media_files:
        label = "видео" if media_kind(f) == "video" else "аудио"
        print(f"  - [{label}] {f}")
    if out_dir:
        print(f"\nПапка для всех транскриптов: {out_dir}")

    print(f"\n--- Загрузка модели Whisper «{model_name}» ---")
    model = whisper.load_model(model_name)
    print("    Модель загружена.\n")

    success, skipped, failed = 0, 0, 0

    for idx, media_path in enumerate(media_files, 1):
        print(f"\n{'='*60}")
        print(f"  [{idx}/{len(media_files)}] {media_path.name}")
        print(f"{'='*60}")

        if skip_existing and transcript_path_for(media_path).exists():
            print("  ⏭ Транскрипт уже существует, пропускаем.")
            skipped += 1
            continue

        try:
            text = transcribe_file(
                media_path,
                model,
                language=language,
                verbose=verbose,
                timestamps=timestamps,
            )
            save_transcript(text, media_path, output_dir=out_dir)
            success += 1
        except Exception as exc:
            print(f"  ✗ Ошибка при обработке {media_path.name}: {exc}")
            failed += 1

    print(f"\n{'='*60}")
    print("  Готово!")
    print(f"  ✓ Успешно:  {success}")
    if skipped:
        print(f"  ⏭ Пропущено: {skipped}")
    if failed:
        print(f"  ✗ Ошибок:   {failed}")
    if out_dir:
        print(f"  Все транскрипты: {out_dir}")
    print(f"{'='*60}\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="transcribator",
        description="Транскрибация аудио и видео через Whisper (MP4, MKV, OGG, MP3, WAV, …)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры:
  transcribator лекция.mp4
  transcribator запись.ogg --language ru
  transcribator папка --model medium --no-collect
        """,
    )
    parser.add_argument(
        "target",
        nargs="?",
        help="Путь к файлу или папке (если не указан — спросит интерактивно)",
    )
    parser.add_argument(
        "--model", "-m",
        default="large-v3",
        choices=["tiny", "base", "small", "medium", "large", "large-v2", "large-v3", "turbo"],
        help="Модель Whisper (по умолчанию: large-v3)",
    )
    parser.add_argument(
        "--language", "-l",
        default=None,
        help="Язык записи, напр. 'ru', 'en' (авто-определение если не указан)",
    )
    parser.add_argument(
        "--recursive", "-r",
        action="store_true",
        default=True,
        help="Рекурсивный поиск в папке (по умолчанию: включён)",
    )
    parser.add_argument(
        "--no-recursive",
        dest="recursive",
        action="store_false",
        help="Только верхний уровень папки",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default=None,
        help="Папка для копий всех транскриптов (по умолчанию для папки: <папка>/transcripts)",
    )
    parser.add_argument(
        "--no-collect",
        dest="collect",
        action="store_false",
        default=True,
        help="Не копировать транскрипты в общую папку transcripts/",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Выводить распознанные сегменты по мере обработки",
    )
    parser.add_argument(
        "--no-timestamps",
        dest="timestamps",
        action="store_false",
        default=True,
        help="Убрать тайм-коды из транскрипта (по умолчанию тайм-коды включены)",
    )
    parser.add_argument(
        "--no-skip",
        dest="skip_existing",
        action="store_false",
        default=True,
        help="Перезаписывать существующие транскрипты",
    )
    return parser.parse_args()


def main() -> None:
    setup_console()
    args = parse_args()

    target = args.target
    timestamps = args.timestamps
    if not target:
        target = input_path("Введите путь к файлу или папке с аудио/видео: ")
        if timestamps:
            ts_input = input("Добавить тайм-коды? (Y/n, по умолчанию да): ").strip().lower()
            timestamps = ts_input not in ("n", "no", "нет", "н")

    run(
        target=target,
        model_name=args.model,
        language=args.language,
        recursive=args.recursive,
        output_dir=args.output_dir,
        collect=args.collect,
        verbose=args.verbose,
        skip_existing=args.skip_existing,
        timestamps=timestamps,
    )


if __name__ == "__main__":
    main()
