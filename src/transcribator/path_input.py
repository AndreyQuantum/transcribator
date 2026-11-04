"""
transcribator.path_input - path input with Tab completion.
Uses the standard readline on Linux/macOS and pyreadline3 on Windows.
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
        # Return the path in the form the user started typing it (with ~)
        if text.startswith("~"):
            match = "~" + match[len(os.path.expanduser("~")):]
        matches.append(match)
    return matches[state] if state < len(matches) else None


def input_path(prompt: str) -> str:
    """input() with Tab path completion. Strips spaces and quotes, expands ~."""
    if readline is None:
        raw = input(prompt)
    else:
        old_completer = readline.get_completer()
        old_delims = readline.get_completer_delims()
        readline.set_completer(_complete_path)
        # Spaces and other characters are part of the path; split only on newline
        readline.set_completer_delims("\n")
        readline.parse_and_bind("tab: complete")
        try:
            raw = input(prompt)
        finally:
            readline.set_completer(old_completer)
            readline.set_completer_delims(old_delims)
    return os.path.expanduser(raw.strip().strip('"'))
