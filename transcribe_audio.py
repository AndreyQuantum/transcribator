"""
transcribe_audio.py
-------------------
Скрипт для транскрибации аудиозаписей с помощью OpenAI Whisper.
Поддерживаемые форматы: .ogg, .mp3, .wav, .flac, .m4a, .opus, .aac, .wma, .webm

Использование:
    # Одиночный файл
    python transcribe_audio.py путь/к/файлу.ogg

    # Папка (рекурсивно)
    python transcribe_audio.py путь/к/папке --recursive

    # С выбором модели
    python transcribe_audio.py путь/к/файлу.ogg --model large-v3

    # С указанием языка (ускоряет распознавание)
    python transcribe_audio.py путь/к/файлу.ogg --language ru

    # С тайм-кодами
    python transcribe_audio.py путь/к/файлу.ogg --timestamps

    # Показать прогресс посегментно
    python transcribe_audio.py путь/к/файлу.ogg --verbose
"""

import whisper
import os
import sys
import argparse
import shutil
import subprocess
from pathlib import Path

from path_input import input_path

# Поддерживаемые аудиоформаты
SUPPORTED_EXTENSIONS = {
    ".ogg", ".mp3", ".wav", ".flac",
    ".m4a", ".opus", ".aac", ".wma",
    ".webm", ".oga", ".spx",
}


# ─────────────────────────────────────────────────────────────────────────────
# Утилиты
# ─────────────────────────────────────────────────────────────────────────────

def find_audio_files(root_dir: str, recursive: bool = True) -> list[Path]:
    """Находит все аудиофайлы поддерживаемых форматов."""
    root = Path(root_dir)
    found = []

    if recursive:
        for ext in SUPPORTED_EXTENSIONS:
            found.extend(root.rglob(f"*{ext}"))
            found.extend(root.rglob(f"*{ext.upper()}"))
    else:
        for ext in SUPPORTED_EXTENSIONS:
            found.extend(root.glob(f"*{ext}"))
            found.extend(root.glob(f"*{ext.upper()}"))

    # Убираем дубликаты и сортируем
    return sorted(set(found))


def ensure_ffmpeg() -> bool:
    """Проверяет наличие ffmpeg в PATH."""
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


def convert_to_wav(src: Path, dst: Path) -> None:
    """
    Конвертирует аудиофайл в WAV через ffmpeg.
    Это нужно для OGG/Opus и других форматов, которые
    Whisper может читать напрямую, но через ffmpeg надёжнее.
    """
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(src),
            "-ar", "16000",       # 16 kHz — оптимально для Whisper
            "-ac", "1",           # Моно
            "-f", "wav",
            str(dst),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Форматирование тайм-кодов
# ─────────────────────────────────────────────────────────────────────────────

def format_timestamp(seconds: float) -> str:
    """Форматирует секунды в HH:MM:SS."""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def format_segments(segments: list[dict]) -> str:
    """Форматирует сегменты Whisper в текст с тайм-кодами."""
    lines = []
    for seg in segments:
        start = format_timestamp(seg["start"])
        end = format_timestamp(seg["end"])
        text = seg["text"].strip()
        lines.append(f"[{start} --> {end}]  {text}")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Транскрибация
# ─────────────────────────────────────────────────────────────────────────────

def transcribe_file(
    audio_path: Path,
    model: whisper.Whisper,
    language: str | None = None,
    verbose: bool = False,
    use_ffmpeg_convert: bool = True,
    timestamps: bool = True,
) -> str:
    """
    Транскрибирует один аудиофайл и возвращает текст.
    OGG/Opus конвертируются во временный WAV для надёжности.
    """
    ext = audio_path.suffix.lower()
    needs_conversion = ext in {".ogg", ".oga", ".opus", ".spx", ".wma", ".webm"}
    temp_wav = None

    try:
        if needs_conversion and use_ffmpeg_convert:
            temp_wav = audio_path.with_suffix(".~tmp.wav")
            print(f"  [конверт.] {ext} → WAV ...")
            convert_to_wav(audio_path, temp_wav)
            input_path = temp_wav
        else:
            input_path = audio_path

        print(f"  [whisper ] Распознавание речи ...")

        result = model.transcribe(
            str(input_path),
            language=language,
            verbose=verbose,
            fp16=False,   # Безопаснее для CPU-окружений
        )

        if timestamps:
            return format_segments(result["segments"])
        return result["text"].strip()

    finally:
        if temp_wav and temp_wav.exists():
            temp_wav.unlink()


# ─────────────────────────────────────────────────────────────────────────────
# Сохранение результата
# ─────────────────────────────────────────────────────────────────────────────

def save_transcript(
    text: str,
    audio_path: Path,
    output_dir: Path | None = None,
    suffix: str = "_transcript",
) -> Path:
    """
    Сохраняет транскрипт рядом с аудио (и опционально в output_dir).
    Возвращает путь к основному файлу транскрипта.
    """
    transcript_name = audio_path.stem + suffix + ".txt"

    # Рядом с аудиофайлом
    local_path = audio_path.parent / transcript_name
    local_path.write_text(text, encoding="utf-8")
    print(f"  ✓ Сохранён: {local_path}")

    # В общую папку, если указана
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        global_path = output_dir / transcript_name
        shutil.copy2(local_path, global_path)
        print(f"  ✓ Копия:    {global_path}")

    return local_path


# ─────────────────────────────────────────────────────────────────────────────
# Главная логика
# ─────────────────────────────────────────────────────────────────────────────

def run(
    target: str,
    model_name: str = "large-v3",
    language: str | None = None,
    recursive: bool = True,
    output_dir: str | None = None,
    verbose: bool = False,
    skip_existing: bool = True,
    timestamps: bool = True,
) -> None:
    target_path = Path(target.strip().strip('"'))

    # Формируем список файлов
    if target_path.is_file():
        if target_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            print(f"Ошибка: неподдерживаемый формат «{target_path.suffix}»")
            print(f"Поддерживаются: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
            sys.exit(1)
        audio_files = [target_path]
    elif target_path.is_dir():
        audio_files = find_audio_files(target_path, recursive=recursive)
        if not audio_files:
            exts = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            print(f"Аудиофайлы не найдены в «{target_path}»")
            print(f"Поддерживаемые форматы: {exts}")
            return
    else:
        print(f"Ошибка: путь не существует — {target_path}")
        sys.exit(1)

    # Проверяем ffmpeg
    has_ffmpeg = ensure_ffmpeg()
    if not has_ffmpeg:
        print(
            "⚠  ffmpeg не найден в PATH.\n"
            "   OGG/Opus/WebM будут переданы напрямую в Whisper (может работать нестабильно).\n"
            "   Установите ffmpeg: https://ffmpeg.org/download.html\n"
        )

    # Папка для всех транскриптов
    out_dir = Path(output_dir) if output_dir else None

    print(f"\nНайдено аудиофайлов: {len(audio_files)}")
    for f in audio_files:
        print(f"  - {f}")

    # Загружаем модель один раз
    print(f"\n--- Загрузка модели Whisper «{model_name}» ---")
    model = whisper.load_model(model_name)
    print("    Модель загружена.\n")

    # Обрабатываем
    success, skipped, failed = 0, 0, 0

    for idx, audio_path in enumerate(audio_files, 1):
        print(f"\n{'='*60}")
        print(f"  [{idx}/{len(audio_files)}] {audio_path.name}")
        print(f"{'='*60}")

        # Пропускаем, если транскрипт уже есть
        existing = audio_path.parent / (audio_path.stem + "_transcript.txt")
        if skip_existing and existing.exists():
            print(f"  ⏭ Транскрипт уже существует, пропускаем.")
            skipped += 1
            continue

        try:
            text = transcribe_file(
                audio_path,
                model,
                language=language,
                verbose=verbose,
                use_ffmpeg_convert=has_ffmpeg,
                timestamps=timestamps,
            )
            save_transcript(text, audio_path, output_dir=out_dir)
            success += 1

        except Exception as exc:
            print(f"  ✗ Ошибка при обработке {audio_path.name}: {exc}")
            failed += 1

    # Итог
    print(f"\n{'='*60}")
    print(f"  Готово!")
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
        description="Транскрибация аудиофайлов через Whisper (OGG, MP3, WAV, FLAC, …)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры:
  python transcribe_audio.py запись.ogg
  python transcribe_audio.py папка_с_аудио --recursive --language ru
  python transcribe_audio.py запись.ogg --model medium --output-dir transcripts
        """,
    )
    parser.add_argument(
        "target",
        nargs="?",
        help="Путь к аудиофайлу или папке (если не указан — спросит интерактивно)",
    )
    parser.add_argument(
        "--model", "-m",
        default="large-v3",
        choices=["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"],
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
        help="Дополнительная папка для копий всех транскриптов",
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


if __name__ == "__main__":
    args = parse_args()

    target = args.target
    if not target:
        target = input_path("Введите путь к аудиофайлу или папке: ")

    run(
        target=target,
        model_name=args.model,
        language=args.language,
        recursive=args.recursive,
        output_dir=args.output_dir,
        verbose=args.verbose,
        skip_existing=args.skip_existing,
        timestamps=args.timestamps,
    )
