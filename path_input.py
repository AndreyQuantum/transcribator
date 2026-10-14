"""
path_input.py — ввод пути с автодополнением по Tab.
На Linux/macOS используется стандартный readline, на Windows — pyreadline3.
"""

import glob
import os

try:
    import readline
except ImportError:
    readline = None


def _complete_path(text: str, state: int):
    expanded = os.path.expanduser(text)
    matches = []
    for match in sorted(glob.glob(glob.escape(expanded) + "*")):
        if os.path.isdir(match):
            match += os.sep
        # Возвращаем путь в том виде, как его начал вводить пользователь (с ~)
        if text.startswith("~"):
            match = "~" + match[len(os.path.expanduser("~")):]
        matches.append(match)
    return matches[state] if state < len(matches) else None


def input_path(prompt: str) -> str:
    """input() с дополнением путей по Tab. Убирает пробелы, кавычки и раскрывает ~."""
    if readline is None:
        raw = input(prompt)
    else:
        old_completer = readline.get_completer()
        old_delims = readline.get_completer_delims()
        readline.set_completer(_complete_path)
        # Пробелы и прочие символы — часть пути, делим только по переводу строки
        readline.set_completer_delims("\n")
        readline.parse_and_bind("tab: complete")
        try:
            raw = input(prompt)
        finally:
            readline.set_completer(old_completer)
            readline.set_completer_delims(old_delims)
    return os.path.expanduser(raw.strip().strip('"'))
