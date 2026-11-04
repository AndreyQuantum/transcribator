"""
transcribator.merge - merges all .txt files from the transcripts/ folder
into a single transcribe_all.txt file.
"""

import sys
import os
from pathlib import Path

from . import setup_console
from .path_input import input_path


def merge_transcripts(root_dir: Path) -> None:
    transcripts_dir = root_dir / "transcripts"

    if not transcripts_dir.exists():
        print(f"❌ Папка transcripts/ не найдена в: {root_dir}")
        sys.exit(1)

    txt_files = sorted(transcripts_dir.glob("*.txt"))

    if not txt_files:
        print(f"⚠️  В папке {transcripts_dir} нет .txt файлов.")
        sys.exit(0)

    output_file = root_dir /'transcripts' / "transcribe_all.txt"

    print(f"📂 Папка с транскриптами : {transcripts_dir}")
    print(f"📄 Найдено файлов        : {len(txt_files)}")
    print(f"💾 Результат сохранится  : {output_file}")
    print()

    with open(output_file, "w", encoding="utf-8") as out:
        for i, txt_path in enumerate(txt_files, start=1):
            header = f"{'=' * 60}\n📄 {txt_path.name}\n{'=' * 60}\n"
            print(f"  [{i}/{len(txt_files)}] {txt_path.name}")

            out.write(header)
            content = txt_path.read_text(encoding="utf-8", errors="replace").strip()
            out.write(content)
            out.write("\n\n")

    print()
    print(f"✅ Готово! Объединено {len(txt_files)} файлов → {output_file}")


def main() -> None:
    setup_console()
    if len(sys.argv) > 1:
        root_dir = Path(sys.argv[1])
    else:
        raw = input_path("Введите путь к папке (где лежит transcripts/): ")
        root_dir = Path(raw)

    if not root_dir.exists() or not root_dir.is_dir():
        print(f"❌ Папка не существует: {root_dir}")
        sys.exit(1)

    merge_transcripts(root_dir)


if __name__ == "__main__":
    main()
