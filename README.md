# 🎬 Lectioner — Транскрибатор видео

Автоматическая транскрибация `.mp4` видеофайлов с помощью [OpenAI Whisper](https://github.com/openai/whisper).  
Скрипт рекурсивно обходит указанную папку, находит все видео и создаёт текстовые транскрипты.

---

## ✨ Возможности

- 📁 Рекурсивный обход папок — обрабатывает видео на любой глубине вложенности
- 📝 Транскрипт сохраняется **рядом с каждым видео** (`название_transcript.txt`)
- 📂 Все транскрипты дублируются в папку **`transcripts/`** в корне указанной папки
- 🚀 Модель Whisper загружается **один раз** для всех файлов
- 🎯 Поддержка GPU (CUDA) через PyTorch

---

## 📋 Требования

- Python 3.10+
- CUDA-совместимая видеокарта (рекомендуется для модели `large-v3`)
- [ffmpeg](https://ffmpeg.org/download.html) — должен быть установлен и доступен в `PATH`

---

## 🚀 Установка

```bash
# 1. Клонируйте репозиторий
git clone <repo-url>
cd lectioner

# 2. Создайте виртуальное окружение
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # Linux/macOS

# 3. Установите зависимости
pip install -r requirements.txt
```

---

## ▶️ Использование

```bash
python transcribate.py
```

Скрипт попросит указать путь к папке с видео:

```
Введите путь к папке с видео: C:\Users\andrey\Videos\Лекции
```

### Результат

```
📁 Лекции/
├── 📁 transcripts/                        ← все транскрипты в одном месте
│   ├── лекция_01_transcript.txt
│   └── лекция_02_transcript.txt
├── 📁 2024/
│   ├── лекция_01.mp4
│   └── лекция_01_transcript.txt           ← рядом с видео
└── 📁 2025/
    ├── лекция_02.mp4
    └── лекция_02_transcript.txt
```

---

## ⚙️ Настройка модели

По умолчанию используется модель `large-v3`. Можно изменить в коде, вызвав `run()` с другой моделью:

| Модель | Размер | Скорость | Точность |
|--------|--------|----------|----------|
| `tiny` | 39 MB | ⚡⚡⚡⚡⚡ | ⭐ |
| `base` | 74 MB | ⚡⚡⚡⚡ | ⭐⭐ |
| `small` | 244 MB | ⚡⚡⚡ | ⭐⭐⭐ |
| `medium` | 769 MB | ⚡⚡ | ⭐⭐⭐⭐ |
| `large-v3` | 1.5 GB | ⚡ | ⭐⭐⭐⭐⭐ |

```python
# Пример вызова с другой моделью
from transcribate import run
run("/path/to/videos", model_name="medium")
```

---

## 🛠️ Стек технологий

- [openai-whisper](https://github.com/openai/whisper) — распознавание речи
- [moviepy](https://zulko.github.io/moviepy/) — извлечение аудио из видео
- [PyTorch](https://pytorch.org/) + CUDA — ускорение на GPU
