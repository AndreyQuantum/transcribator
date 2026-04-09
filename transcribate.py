import whisper
import os
from moviepy import VideoFileClip

def transcribe_video(video_path, model_name="large-v3"):
    # 1. Проверяем существование файла
    if not os.path.exists(video_path):
        print("Файл не найден!")
        return

    audio_temp = "temp_audio.mp3"
    
    try:
        # 2. Извлекаем аудио из видео
        print("--- Извлечение аудиодорожки ---")
        video = VideoFileClip(video_path)
        video.audio.write_audiofile(audio_temp, logger=None)
        video.close()

        # 3. Загружаем модель Whisper
        # Модели: tiny, base, small, medium, large
        print(f"--- Загрузка модели Whisper ({model_name}) ---")
        model = whisper.load_model(model_name)

        # 4. Распознаем текст
        print("--- Распознавание (это может занять время) ---")
        result = model.transcribe(audio_temp)

        # Выводим результат
        print("\nРезультат распознавания:\n")
        print(result["text"])
        
        # Опционально: сохраняем в текстовый файл
        with open("transcription.txt", "w", encoding="utf-8") as f:
            f.write(result["text"])
            
    finally:
        # 5. Удаляем временный аудиофайл
        if os.path.exists(audio_temp):
            os.remove(audio_temp)
            print("\n--- Временные файлы удалены ---")

if __name__ == "__main__":
    path = input("Введите путь к видеофайлу: ").strip('"')
    transcribe_video(path)