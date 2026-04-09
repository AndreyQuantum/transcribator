# 🎙️ Lectioner — Транскрибатор видео и аудио

Автоматическая транскрибация медиафайлов с помощью [OpenAI Whisper](https://github.com/openai/whisper).  
Проект содержит два независимых скрипта: для **видео** и для **аудио**.

---

## ✨ Возможности

| | `transcribate.py` (видео) | `transcribe_audio.py` (аудио) |
|---|---|---|
| Форматы | `.mp4` | `.ogg` `.opus` `.mp3` `.wav` `.flac` `.m4a` `.aac` `.wma` `.webm` |
| Рекурсивный обход папок | ✅ | ✅ |
| Транскрипт рядом с файлом | ✅ | ✅ |
| Общая папка `transcripts/` | ✅ | ✅ (опционально) |
| Пропуск уже готовых транскриптов | — | ✅ |
| Выбор языка (ускорение) | — | ✅ |
| CLI с аргументами | — | ✅ |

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

## 🎬 Транскрибация видео — `transcribate.py`

Рекурсивно находит все `.mp4` файлы в папке и создаёт текстовые транскрипты.

```bash
python transcribate.py
```

Скрипт запросит путь к папке:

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

## 🎙️ Транскрибация аудио — `transcribe_audio.py`

Поддерживает `.ogg`, `.opus`, `.mp3`, `.wav`, `.flac`, `.m4a`, `.aac`, `.wma`, `.webm`.  
OGG/Opus конвертируются во временный WAV через ffmpeg для надёжной работы с Whisper.

### Примеры использования

```bash
# Один файл (интерактивно спросит путь, если не указан)
python transcribe_audio.py запись.ogg

# Папка рекурсивно + явное указание языка (ускоряет распознавание)
python transcribe_audio.py папка_с_аудио --language ru

# Сохранить все транскрипты ещё и в общую папку
python transcribe_audio.py папка_с_аудио --output-dir transcripts

# Выбрать другую модель
python transcribe_audio.py запись.ogg --model medium

# Показывать распознанные сегменты в реальном времени
python transcribe_audio.py запись.ogg --verbose

# Перезаписать уже существующие транскрипты
python transcribe_audio.py папка --no-skip

# Только верхний уровень папки (без рекурсии)
python transcribe_audio.py папка --no-recursive
```

### Все аргументы CLI

| Аргумент | Краткая форма | По умолчанию | Описание |
|---|---|---|---|
| `target` | — | _(интерактивно)_ | Путь к файлу или папке |
| `--model` | `-m` | `large-v3` | Модель Whisper |
| `--language` | `-l` | _(авто)_ | Язык записи (`ru`, `en`, …) |
| `--recursive` | `-r` | включён | Рекурсивный поиск |
| `--no-recursive` | — | — | Только верхний уровень |
| `--output-dir` | `-o` | — | Папка для копий транскриптов |
| `--verbose` | `-v` | выкл. | Вывод сегментов в процессе |
| `--no-skip` | — | — | Перезаписывать готовые транскрипты |

---

## ⚙️ Модели Whisper

По умолчанию используется `large-v3`. Можно выбрать другую под свои нужды:

| Модель | Размер | Скорость | Точность |
|--------|--------|----------|----------|
| `tiny` | 39 MB | ⚡⚡⚡⚡⚡ | ⭐ |
| `base` | 74 MB | ⚡⚡⚡⚡ | ⭐⭐ |
| `small` | 244 MB | ⚡⚡⚡ | ⭐⭐⭐ |
| `medium` | 769 MB | ⚡⚡ | ⭐⭐⭐⭐ |
| `large-v3` | 1.5 GB | ⚡ | ⭐⭐⭐⭐⭐ |

---

## 🛠️ Стек технологий

- [openai-whisper](https://github.com/openai/whisper) — распознавание речи
- [moviepy](https://zulko.github.io/moviepy/) — извлечение аудио из видео (для `transcribate.py`)
- [ffmpeg](https://ffmpeg.org/) — конвертация аудио (OGG/Opus → WAV)
- [PyTorch](https://pytorch.org/) + CUDA — ускорение на GPU
