from __future__ import annotations

from pathlib import Path
import sys
import types as pytypes
from unittest import mock

import pytest

# Ensure lightweight CI without python-dotenv can still import ui helpers
if "dotenv" not in sys.modules:
    try:
        import dotenv  # noqa: F401
    except ImportError:
        fake_dotenv = pytypes.ModuleType("dotenv")
        fake_dotenv.load_dotenv = lambda *args, **kwargs: False
        sys.modules["dotenv"] = fake_dotenv

from ui import (
    APP_VERSION,
    UserSettings,
    clear_analysis_cache,
    fetch_gemini_text_models,
    get_analysis_cache_stats,
)


def test_app_version_and_settings_backwards_compat(tmp_path: Path) -> None:
    assert APP_VERSION == "v1.3.0-alpha"
    settings_file = tmp_path / "user_settings.json"
    settings_file.write_text('{"ui_lang": "tr", "speech_lang": "tr"}', encoding="utf-8")
    with mock.patch("ui.SETTINGS_FILE", settings_file):
        loaded = UserSettings.load()
    assert loaded.ui_lang == "tr"
    assert loaded.speech_lang == "tr"
    assert loaded.whisper_model == "large-v3"
    assert loaded.ollama_url == "http://127.0.0.1:11434"
    assert loaded.gemini_model == "gemini-3.5-flash"


def test_analysis_cache_stats_and_clear_preserve_thumbs(tmp_path: Path) -> None:
    cache_dir = tmp_path / ".cache"
    thumbs_dir = cache_dir / "thumbs"
    thumbs_dir.mkdir(parents=True)

    f1 = cache_dir / "transcript_a.json"
    f2 = cache_dir / "rough_analysis_b.json"
    f3 = cache_dir / "nested.tmp"
    thumb = thumbs_dir / "thumb_123.jpg"

    f1.write_bytes(b"a" * 1024)
    f2.write_bytes(b"b" * 2048)
    f3.write_bytes(b"keep")
    thumb.write_bytes(b"jpg" * 100)

    count, total_bytes = get_analysis_cache_stats(cache_dir)
    assert count == 2
    assert total_bytes == 3072

    del_count, del_bytes = clear_analysis_cache(cache_dir)
    assert del_count == 2
    assert del_bytes == 3072
    assert not f1.exists() and not f2.exists()
    assert f3.exists()
    assert thumb.exists() and thumb.stat().st_size == 300

    assert get_analysis_cache_stats(cache_dir) == (0, 0)


def test_fetch_gemini_text_models_filters_non_text_models() -> None:
    class _FakeModel:
        def __init__(self, name: str):
            self.name = name

    class _FakeHttpOptions:
        def __init__(self, timeout=None):
            self.timeout = timeout

    class _FakeModels:
        def list(self):
            return [
                _FakeModel("models/gemini-3.5-flash-lite"),
                _FakeModel("models/gemini-3.5-flash"),
                _FakeModel("models/gemini-3.5-flash"),  # duplicate
                _FakeModel("models/gemini-2.5-flash-image"),
                _FakeModel("models/text-embedding-004"),
                _FakeModel("models/gemini-2.5-flash-tts"),
                _FakeModel("models/veo-2.0"),
                _FakeModel("models/gemini-2.5-flash"),
            ]

    class _FakeClient:
        def __init__(self, api_key, http_options=None):
            self.models = _FakeModels()

    fake_types = pytypes.ModuleType("google.genai.types")
    fake_types.HttpOptions = _FakeHttpOptions
    fake_genai = pytypes.ModuleType("google.genai")
    fake_genai.Client = _FakeClient
    fake_genai.types = fake_types
    fake_google = pytypes.ModuleType("google")
    fake_google.genai = fake_genai

    with mock.patch.dict(
        sys.modules,
        {"google": fake_google, "google.genai": fake_genai, "google.genai.types": fake_types},
    ):
        models = fetch_gemini_text_models("fake-key")

    assert models == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-2.5-flash",
    ]
    with pytest.raises(ValueError):
        fetch_gemini_text_models("   ")
