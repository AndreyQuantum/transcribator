import whisper
import os
import shutil
from moviepy import VideoFileClip

from path_input import input_path


# ─────────────────────────────────────────────────────────────────────────────
# Форматирование тайм-кодов
# ─────────────────────────────────────────────────────────────────────────────

def format_timestamp(seconds):
    """Форматирует секунды в HH:MM:SS."""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def format_segments(segments):
    """Форматирует сегменты Whisper в текст с тайм-кодами."""
    lines = []
    for seg in segments:
        start = format_timestamp(seg["start"])
        end = format_timestamp(seg["end"])
        text = seg["text"].strip()
        lines.append(f"[{start} --> {end}]  {text}")
    return "\n".join(lines)

def find_mp4_files(root_dir):
    """Рекурсивно находит все .mp4 файлы в папке."""
    mp4_files = []
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.lower().endswith(".mp4"):
                mp4_files.append(os.path.join(dirpath, filename))
    return mp4_files


def transcribe_video(video_path, model, audio_temp="temp_audio.mp3", timestamps=True):
    """Транскрибирует одно видео и возвращает текст (с тайм-кодами или без)."""
    print(f"\n{'='*60}")
    print(f"  Обработка: {video_path}")
    print(f"{'='*60}")

    try:
        # Извлекаем аудио из видео
        print("  [1/2] Извлечение аудиодорожки...")
        video = VideoFileClip(video_path)
        video.audio.write_audiofile(audio_temp, logger=None)
        video.close()

        # Распознаем текст
        print("  [2/2] Распознавание речи (это может занять время)...")
        result = model.transcribe(audio_temp)
        if timestamps:
            return format_segments(result["segments"])
        return result["text"]

    finally:
        if os.path.exists(audio_temp):
            os.remove(audio_temp)


def run_single_file(video_path, model_name="large-v3", timestamps=True):
    """Транскрибирует один видеофайл и сохраняет транскрипт рядом с ним."""
    if not os.path.isfile(video_path):
        print(f"Ошибка: файл не найден — {video_path}")
        return

    if not video_path.lower().endswith(".mp4"):
        print(f"Ошибка: файл не является .mp4 — {video_path}")
        return

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    transcript_filename = f"{video_name}_transcript.txt"
    transcript_path = os.path.join(os.path.dirname(video_path), transcript_filename)

    if os.path.exists(transcript_path):
        print(f"  ⏭ Пропускаем (транскрипт уже есть): {transcript_path}")
        return

    print(f"\n--- Загрузка модели Whisper ({model_name}) ---")
    model = whisper.load_model(model_name)

    text = transcribe_video(video_path, model, timestamps=timestamps)

    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"\n{'='*60}")
    print(f"  ✓ Транскрипт сохранён: {transcript_path}")
    print(f"{'='*60}\n")


def run(root_dir, model_name="large-v3", timestamps=True):
    # Проверяем существование папки
    if not os.path.isdir(root_dir):
        print(f"Ошибка: папка не найдена — {root_dir}")
        return

    # Ищем все .mp4 файлы рекурсивно
    mp4_files = find_mp4_files(root_dir)
    if not mp4_files:
        print("В указанной папке не найдено ни одного .mp4 файла.")
        return

    print(f"\nНайдено видеофайлов: {len(mp4_files)}")
    for f in mp4_files:
        print(f"  - {f}")

    # Создаём папку transcripts в корне указанной папки
    transcripts_dir = os.path.join(root_dir, "transcripts")
    os.makedirs(transcripts_dir, exist_ok=True)
    print(f"\nПапка для всех транскриптов: {transcripts_dir}")

    # Загружаем модель один раз для всех файлов
    print(f"\n--- Загрузка модели Whisper ({model_name}) ---")
    model = whisper.load_model(model_name)

    # Обрабатываем каждый файл
    processed = 0
    skipped = 0
    for video_path in mp4_files:
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        transcript_filename = f"{video_name}_transcript.txt"

        # Путь рядом с видео
        local_transcript_path = os.path.join(
            os.path.dirname(video_path), transcript_filename
        )
        # Путь в общей папке transcripts/
        global_transcript_path = os.path.join(transcripts_dir, transcript_filename)

        # Пропускаем, если транскрипт уже существует рядом с видео
        if os.path.exists(local_transcript_path):
            print(f"\n  ⏭ Пропускаем (транскрипт уже есть): {video_path}")
            skipped += 1
            continue

        text = transcribe_video(video_path, model, timestamps=timestamps)

        # Сохраняем рядом с видео
        with open(local_transcript_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"  ✓ Транскрипт сохранён: {local_transcript_path}")

        # Копируем в общую папку transcripts/
        shutil.copy2(local_transcript_path, global_transcript_path)
        print(f"  ✓ Скопирован в:         {global_transcript_path}")
        processed += 1

    print(f"\n{'='*60}")
    print(f"  Готово! Обработано файлов: {processed}")
    print(f"  Пропущено (уже есть транскрипт): {skipped}")
    print(f"  Все транскрипты также в:  {transcripts_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    path = input_path("Введите путь к файлу или папке с видео: ")
    ts_input = input("Добавить тайм-коды? (Y/n, по умолчанию да): ").strip().lower()
    use_timestamps = ts_input not in ("n", "no", "нет", "н")
    if os.path.isfile(path):
        run_single_file(path, timestamps=use_timestamps)
    else:
        run(path, timestamps=use_timestamps)