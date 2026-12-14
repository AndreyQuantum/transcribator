"""
transcribator.transcribe
------------------------
Audio and video transcription with GigaAM.
The file type (audio or video) is detected by its extension. ffmpeg extracts
the sound track of any file into a temporary 16 kHz mono WAV, so audio and
video go through the same pipeline after that.

Usage:
    # Single file (audio or video)
    transcribator path/to/file.mp4

    # Folder: finds both audio and video recursively
    transcribator path/to/folder

    # Choose model and language
    transcribator path/to/folder --model v4_ctc --language ru
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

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
# Models and languages
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_MODEL = "v4_rnnt"
MULTILINGUAL_MODEL = "multilingual_v2_rnnt"
MODEL_CHOICES = ("v4_rnnt", "v4_ctc", "multilingual_v2_rnnt", "v3_e2e_rnnt")

_MULTILINGUAL_LANGUAGES = frozenset({
    "ru", "en", "kk", "ky", "uz", "be", "fr", "es", "ba", "ka", "hy",
    "ro", "tk", "az", "tg", "de", "it", "nl", "pl", "pt", "tt",
})
MODEL_LANGUAGES: dict[str, frozenset[str]] = {
    "v4_rnnt": frozenset({"ru", "en"}),
    "v4_ctc": frozenset({"ru", "en"}),
    "v3_e2e_rnnt": frozenset({"ru"}),
    MULTILINGUAL_MODEL: _MULTILINGUAL_LANGUAGES,
}
LANGUAGE_ALIASES = {"kz": "kk"}
# Модели только с одной (пунктуационной) головой: режима --raw у них нет
SINGLE_HEAD_MODELS = frozenset({"v3_e2e_rnnt"})

# Приблизительный размер весов, ГБ
MODEL_SIZES_GB = {
    "v4_rnnt": "0.5", "v4_ctc": "0.47",
    "multilingual_v2_rnnt": "1.6", "v3_e2e_rnnt": "0.45",
}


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
            "-ar", "16000",       # 16 kHz, the sample rate GigaAM works with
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


def format_segments(segments: list) -> str:
    """Format GigaAM segments (objects with .start, .end, .text) as text with timestamps."""
    lines = []
    for seg in segments:
        start = format_timestamp(seg.start)
        end = format_timestamp(seg.end)
        text = seg.text.strip()
        lines.append(f"[{start} --> {end}]  {text}")
    return "\n".join(lines)


def join_segments(segments: list) -> str:
    """Join segment texts without timestamps: one line per segment, empty ones dropped."""
    texts = (seg.text.strip() for seg in segments)
    return "\n".join(t for t in texts if t)


# ─────────────────────────────────────────────────────────────────────────────
# Model selection and loading
# ─────────────────────────────────────────────────────────────────────────────

def _parse_language(language: str | None) -> list[str] | None:
    """Normalize --language into a list of codes; None means auto-detection."""
    if language is None:
        return None
    lang = language.strip().lower()
    if lang in ("", "auto"):
        return None
    return [LANGUAGE_ALIASES.get(part, part) for part in lang.split("-")]


def resolve_model(
    model: str | None, language: str | None, raw: bool
) -> tuple[str, str | None, str | None]:
    """Pick the model and the language argument for GigaAM.

    Returns (model_name, gigaam_language, note). Raises ValueError with a
    Russian message on invalid input.
    """
    parts = _parse_language(language)
    note = None

    if model is None:
        if parts is None or all(p in MODEL_LANGUAGES[DEFAULT_MODEL] for p in parts):
            model = DEFAULT_MODEL
        elif all(p in _MULTILINGUAL_LANGUAGES for p in parts):
            model = MULTILINGUAL_MODEL
            unsupported = next(p for p in parts if p not in MODEL_LANGUAGES[DEFAULT_MODEL])
            note = f"Язык «{unsupported}» не поддерживается v4, выбрана {MULTILINGUAL_MODEL}"
        else:
            bad = next(p for p in parts if p not in _MULTILINGUAL_LANGUAGES)
            raise ValueError(
                f"неизвестный язык «{bad}». Поддерживаются: "
                + ", ".join(sorted(_MULTILINGUAL_LANGUAGES))
            )
    else:
        if model not in MODEL_LANGUAGES:
            raise ValueError(
                f"неизвестная модель «{model}». Доступны: {', '.join(MODEL_CHOICES)}"
            )
        supported = MODEL_LANGUAGES[model]
        for p in parts or []:
            if p not in supported:
                msg = f"модель {model} не поддерживает язык «{p}»."
                if p in _MULTILINGUAL_LANGUAGES:
                    msg += f" Используйте --model {MULTILINGUAL_MODEL}"
                else:
                    msg += f" Поддерживаются: {', '.join(sorted(supported))}"
                raise ValueError(msg)

    if raw and model in SINGLE_HEAD_MODELS:
        raise ValueError(
            f"модель {model} выдаёт только текст с пунктуацией, режим --raw недоступен"
        )

    gigaam_language = None
    if model == MULTILINGUAL_MODEL and parts is not None:
        gigaam_language = "-".join(parts)
    return model, gigaam_language, note


def resolve_model_or_exit(
    model: str | None, language: str | None, raw: bool
) -> tuple[str, str | None, str | None]:
    """resolve_model, but print "Ошибка: ..." and exit with code 1 on invalid input."""
    try:
        return resolve_model(model, language, raw)
    except ValueError as exc:
        print(f"Ошибка: {exc}")
        sys.exit(1)


def load_model(model_name: str, device: str = "auto"):
    """Load a GigaAM model (downloads the weights to ~/.cache/gigaam on first use)."""
    print(f"\n--- Загрузка модели GigaAM «{model_name}» ---")
    weights = Path(os.path.expanduser("~/.cache/gigaam")) / f"{model_name}.ckpt"
    if not weights.exists():
        print(
            f"    Веса (~{MODEL_SIZES_GB.get(model_name, '0.5')} ГБ) будут скачаны "
            "в ~/.cache/gigaam, при первом запуске это займёт время."
        )

    import torch

    if device == "cuda" and not torch.cuda.is_available():
        print("Ошибка: выбран --device cuda, но CUDA недоступна. Используйте --device cpu или auto.")
        sys.exit(1)

    import gigaam
    import gigaam.vad_utils

    try:
        model = gigaam.load_model(model_name, device=None if device == "auto" else device)
        # Детектор речи скачивается лениво внутри transcribe_longform: прогреваем его здесь,
        # чтобы ошибки загрузки и контрольной суммы обрабатывались так же.
        # Ключ lru_cache должен совпадать с вызовом внутри gigaam (vad_utils.segment_audio_file),
        # иначе VAD загрузится второй раз.
        gigaam.vad_utils.get_vad_model(model._device, model_path=None)
    except AssertionError as exc:
        print(
            f"Ошибка: {exc}\n"
            "Файл весов скачан не полностью. Удалите файл, указанный выше, "
            "и запустите команду снова."
        )
        sys.exit(1)
    except OSError as exc:
        print(
            f"Ошибка загрузки весов GigaAM: {exc}\n"
            "Проверьте подключение к интернету и запустите команду снова."
        )
        sys.exit(1)
    except RuntimeError as exc:
        print(f"Ошибка загрузки модели GigaAM: {exc}")
        if "out of memory" in str(exc).lower():
            print("Не хватает видеопамяти. Попробуйте --device cpu или модель поменьше.")
        sys.exit(1)

    used = next(model.parameters()).device
    print(f"    Модель загружена. Устройство: {used}\n")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Transcription
# ─────────────────────────────────────────────────────────────────────────────

def transcribe_file(
    media_path: Path,
    model,
    language: str | None = None,
    verbose: bool = False,
    timestamps: bool = True,
    raw: bool = False,
) -> str:
    """Transcribe a single audio or video file and return the text."""
    with tempfile.TemporaryDirectory(prefix="transcribe_") as tmp:
        wav_path = Path(tmp) / "audio.wav"

        kind = "видео" if media_kind(media_path) == "video" else "аудио"
        print(f"  [1/2] Извлечение звука ({kind}, {media_path.suffix.lower()}) ...")
        extract_audio(media_path, wav_path)

        print("  [2/2] Распознавание речи (это может занять время) ...")
        started = time.perf_counter()
        result = model.transcribe_longform(
            str(wav_path), **({"language": language} if language else {})
        )
        elapsed = time.perf_counter() - started

    if isinstance(result, dict):
        result = result["raw" if raw else "e2e"]
    segments = result.segments
    print(f"  Распознавание заняло {elapsed:.1f} с")

    if not segments:
        print("  ⚠ Речь не обнаружена")
        return ""

    if verbose:
        print(format_segments(segments))

    if timestamps:
        return format_segments(segments)
    return join_segments(segments)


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
    model_name: str | None = None,
    language: str | None = None,
    recursive: bool = True,
    output_dir: str | None = None,
    collect: bool = True,
    verbose: bool = False,
    skip_existing: bool = True,
    timestamps: bool = True,
    raw: bool = False,
    device: str = "auto",
) -> None:
    model_name, gigaam_language, note = resolve_model_or_exit(model_name, language, raw)
    if note:
        print(note)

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

    model = load_model(model_name, device)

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
                language=gigaam_language,
                verbose=verbose,
                timestamps=timestamps,
                raw=raw,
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
        description="Транскрибация аудио и видео через GigaAM (MP4, MKV, OGG, MP3, WAV, …)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры:
  transcribator лекция.mp4
  transcribator запись.ogg --language ru
  transcribator интервью.mp3 --language kk
  transcribator запись.ogg --raw
  transcribator папка --model v4_ctc --no-collect
        """,
    )
    parser.add_argument(
        "target",
        nargs="?",
        help="Путь к файлу или папке (если не указан — спросит интерактивно)",
    )
    parser.add_argument(
        "--model", "-m",
        default=None,
        choices=MODEL_CHOICES,
        help=(
            f"Модель GigaAM (по умолчанию: {DEFAULT_MODEL}; если --language не ru/en, "
            f"автоматически выбирается {MULTILINGUAL_MODEL})"
        ),
    )
    parser.add_argument(
        "--language", "-l",
        default=None,
        help=(
            "Язык записи (по умолчанию: авто). v4 поддерживает ru и en, "
            f"{MULTILINGUAL_MODEL} - 21 язык (ru, en, kk, ky, uz, be, fr, es, ba, ka, hy, "
            "ro, tk, az, tg, de, it, nl, pl, pt, tt). Допустимы смеси, напр. 'ru-en'"
        ),
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Текст без пунктуации и заглавных букв (из «сырой» головы модели)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Устройство для модели (по умолчанию: auto - CUDA, если доступна)",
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
        help="Выводить распознанные сегменты после обработки каждого файла",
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

    # Невалидные флаги отсекаем до интерактивных вопросов
    resolve_model_or_exit(args.model, args.language, args.raw)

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
        raw=args.raw,
        device=args.device,
    )


if __name__ == "__main__":
    main()
