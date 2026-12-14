import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from transcribator import transcribe
from transcribator.transcribe import (
    format_segments,
    format_timestamp,
    join_segments,
    resolve_model,
    resolve_model_or_exit,
)


def seg(start, end, text):
    return SimpleNamespace(start=start, end=end, text=text)


def test_default_auto():
    assert resolve_model(None, None, False) == ("v4_rnnt", None, None)
    assert resolve_model(None, "", False) == ("v4_rnnt", None, None)
    assert resolve_model(None, " Auto ", False) == ("v4_rnnt", None, None)


def test_ru_en_use_v4_without_language():
    assert resolve_model(None, "ru", False) == ("v4_rnnt", None, None)
    assert resolve_model(None, "en", False) == ("v4_rnnt", None, None)
    assert resolve_model(None, "ru-en", False) == ("v4_rnnt", None, None)


def test_kk_switches_to_multilingual_with_note():
    name, lang, note = resolve_model(None, "kk", False)
    assert (name, lang) == ("multilingual_v2_rnnt", "kk")
    assert "«kk»" in note and "multilingual_v2_rnnt" in note


def test_kz_alias():
    name, lang, _ = resolve_model(None, "kz", False)
    assert (name, lang) == ("multilingual_v2_rnnt", "kk")


def test_mixture_with_non_v4_part():
    name, lang, _ = resolve_model(None, "ru-kz", False)
    assert (name, lang) == ("multilingual_v2_rnnt", "ru-kk")


def test_unknown_code():
    with pytest.raises(ValueError, match="xx"):
        resolve_model(None, "xx", False)


def test_explicit_v4_with_kk_suggests_multilingual():
    with pytest.raises(ValueError, match="--model multilingual_v2_rnnt") as e:
        resolve_model("v4_rnnt", "kk", False)
    assert "v4_rnnt" in str(e.value)


def test_explicit_multilingual_passthrough():
    assert resolve_model("multilingual_v2_rnnt", "ru-en", False) == (
        "multilingual_v2_rnnt", "ru-en", None)
    assert resolve_model("multilingual_v2_rnnt", None, False) == (
        "multilingual_v2_rnnt", None, None)


def test_v3_language_rules():
    assert resolve_model("v3_e2e_rnnt", "ru", False) == ("v3_e2e_rnnt", None, None)
    with pytest.raises(ValueError, match="v3_e2e_rnnt"):
        resolve_model("v3_e2e_rnnt", "en", False)


def test_raw_with_v3_errors():
    with pytest.raises(ValueError, match="--raw"):
        resolve_model("v3_e2e_rnnt", None, True)
    assert resolve_model("v4_ctc", None, True)[0] == "v4_ctc"


def test_case_and_whitespace():
    assert resolve_model(None, "  KZ ", False) == ("multilingual_v2_rnnt", "kk", resolve_model(None, "kk", False)[2])
    assert resolve_model(None, " RU-EN ", False)[0] == "v4_rnnt"


def test_format_timestamp():
    assert format_timestamp(0) == "00:00:00"
    assert format_timestamp(3725.9) == "01:02:05"


def test_format_segments():
    out = format_segments([seg(0.0, 2.5, " Привет. "), seg(65, 3700, "Пока")])
    assert out == "[00:00:00 --> 00:00:02]  Привет.\n[00:01:05 --> 01:01:40]  Пока"


def test_join_segments_drops_empty():
    assert join_segments([seg(0, 1, " a "), seg(1, 2, "  "), seg(2, 3, "b")]) == "a\nb"
    assert join_segments([]) == ""


def test_import_does_not_load_gigaam():
    code = "import sys, transcribator.transcribe; sys.exit(1 if 'gigaam' in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_resolve_model_or_exit_ok():
    assert resolve_model_or_exit(None, "kk", False)[0] == "multilingual_v2_rnnt"


def test_resolve_model_or_exit_prints_and_exits(capsys):
    with pytest.raises(SystemExit) as exc:
        resolve_model_or_exit(None, "xx", False)
    assert exc.value.code == 1
    assert capsys.readouterr().out.startswith("Ошибка:")


# ── transcribe_file: runtime branches (no real gigaam/torch) ────────────────
class FakeModel:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def transcribe_longform(self, path, **kwargs):
        self.calls.append(kwargs)
        return self.result


@pytest.fixture
def no_extract(monkeypatch):
    monkeypatch.setattr(transcribe, "extract_audio", lambda src, dst: None)


def _heads():
    e2e = SimpleNamespace(segments=[seg(0, 1, "Привет."), seg(1, 2, "Мир.")])
    raw = SimpleNamespace(segments=[seg(0, 1, "привет"), seg(1, 2, "мир")])
    return {"e2e": e2e, "raw": raw}


def test_transcribe_file_default_uses_e2e(no_extract):
    model = FakeModel(_heads())
    out = transcribe.transcribe_file(Path("a.wav"), model)
    assert "Привет." in out and "привет" not in out
    assert out.startswith("[00:00:00 --> 00:00:01]")


def test_transcribe_file_raw_uses_raw_head(no_extract):
    model = FakeModel(_heads())
    out = transcribe.transcribe_file(Path("a.wav"), model, raw=True, timestamps=False)
    assert out == "привет\nмир"


def test_transcribe_file_single_head_object(no_extract):
    model = FakeModel(SimpleNamespace(segments=[seg(0, 1, "Один.")]))
    assert transcribe.transcribe_file(Path("a.wav"), model, timestamps=False) == "Один."


def test_transcribe_file_language_kwarg(no_extract):
    model = FakeModel(_heads())
    transcribe.transcribe_file(Path("a.wav"), model)
    transcribe.transcribe_file(Path("a.wav"), model, language="kk")
    assert model.calls == [{}, {"language": "kk"}]


def test_transcribe_file_empty_segments(no_extract):
    assert transcribe.transcribe_file(Path("a.wav"), FakeModel(SimpleNamespace(segments=[]))) == ""
    empty = {"e2e": SimpleNamespace(segments=[]), "raw": SimpleNamespace(segments=[])}
    assert transcribe.transcribe_file(Path("a.wav"), FakeModel(empty), raw=True) == ""


# ── load_model: exit paths with fake torch/gigaam ───────────────────────────
class FakeParam:
    device = "fake-device"


class LoadedModel:
    _device = "dev0"

    def parameters(self):
        return iter([FakeParam()])


@pytest.fixture
def fake_libs(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    state = SimpleNamespace(cuda=True, load=lambda *a, **k: LoadedModel(), vad_calls=[], load_calls=[])

    torch = types.ModuleType("torch")
    torch.cuda = SimpleNamespace(is_available=lambda: state.cuda)

    gigaam = types.ModuleType("gigaam")

    def load_model(name, device=None):
        state.load_calls.append((name, device))
        return state.load(name, device)

    gigaam.load_model = load_model
    vad = types.ModuleType("gigaam.vad_utils")
    vad.get_vad_model = lambda device, model_path=None: state.vad_calls.append((device, model_path))
    gigaam.vad_utils = vad

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "gigaam", gigaam)
    monkeypatch.setitem(sys.modules, "gigaam.vad_utils", vad)
    return state


def _raiser(exc):
    def f(*a, **k):
        raise exc
    return f


def test_load_model_cuda_unavailable(fake_libs, capsys):
    fake_libs.cuda = False
    with pytest.raises(SystemExit) as e:
        transcribe.load_model("v4_rnnt", device="cuda")
    assert e.value.code == 1
    assert "CUDA недоступна" in capsys.readouterr().out
    assert fake_libs.load_calls == []


def test_load_model_assertion_error(fake_libs, capsys):
    fake_libs.load = _raiser(AssertionError("checksum mismatch"))
    with pytest.raises(SystemExit) as e:
        transcribe.load_model("v4_rnnt")
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "checksum mismatch" in out and "Удалите файл" in out


def test_load_model_oserror(fake_libs, capsys):
    fake_libs.load = _raiser(OSError("network down"))
    with pytest.raises(SystemExit) as e:
        transcribe.load_model("v4_rnnt")
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "network down" in out and "подключение к интернету" in out


def test_load_model_cuda_oom(fake_libs, capsys):
    fake_libs.load = _raiser(RuntimeError("CUDA out of memory"))
    with pytest.raises(SystemExit) as e:
        transcribe.load_model("v4_rnnt")
    assert e.value.code == 1
    assert "--device cpu" in capsys.readouterr().out


def test_load_model_success(fake_libs):
    model = transcribe.load_model("v4_rnnt", device="cpu")
    assert isinstance(model, LoadedModel)
    assert fake_libs.load_calls == [("v4_rnnt", "cpu")]
    assert fake_libs.vad_calls == [("dev0", None)]


def test_load_model_auto_device_passes_none(fake_libs):
    transcribe.load_model("v4_rnnt")
    assert fake_libs.load_calls == [("v4_rnnt", None)]
