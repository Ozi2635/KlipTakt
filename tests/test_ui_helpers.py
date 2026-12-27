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
    APP_ICON_PATH,
    APP_VERSION,
    I18n,
    UserSettings,
    clear_analysis_cache,
    fetch_gemini_text_models,
    get_analysis_cache_stats,
    normalize_editor_format,
    normalize_montage_game_profile,
    resolve_ai_action_guard_state,
    resolve_ai_status_badge,
    resolve_shorts_middle_card_mode,
)


def test_app_version_and_settings_backwards_compat(tmp_path: Path) -> None:
    import struct

    assert APP_VERSION == "v1.3.0"
    assert APP_ICON_PATH.is_file()
    ico_hdr = APP_ICON_PATH.read_bytes()[:6]
    reserved, ico_type, img_count = struct.unpack("<HHH", ico_hdr)
    assert (reserved, ico_type, img_count) == (0, 1, 6)
    settings_file = tmp_path / "user_settings.json"
    settings_file.write_text('{"ui_lang": "tr", "speech_lang": "tr"}', encoding="utf-8")
    with mock.patch("ui.SETTINGS_FILE", settings_file):
        loaded = UserSettings.load()
    assert loaded.ui_lang == "tr"
    assert loaded.speech_lang == "tr"
    assert loaded.whisper_model == "large-v3"
    assert loaded.ollama_url == "http://127.0.0.1:11434"
    assert loaded.gemini_model == "gemini-3.5-flash-lite"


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


def test_ai_action_guard_state_no_media_single_and_multitrack() -> None:
    tr = I18n("tr")
    en = I18n("en")

    # 1) No media loaded -> Off
    code, lbl_key, desc_key = resolve_ai_action_guard_state(False, None, None)
    assert code == "off"
    assert tr.t(lbl_key) == "Kapalı"
    assert en.t(lbl_key) == "Off"
    assert desc_key == "ai_action_soon_desc"

    # 2) Single-track video (mic == game) -> Off
    code, lbl_key, desc_key = resolve_ai_action_guard_state(True, 1, 1)
    assert code == "off"
    assert tr.t(lbl_key) == "Kapalı"
    assert en.t(lbl_key) == "Off"
    assert desc_key == "ai_action_soon_desc"

    # 3) Multi-track video with separate game track (mic != game) -> Auto — Audio Active
    code, lbl_key, desc_key = resolve_ai_action_guard_state(True, 1, 2)
    assert code == "auto"
    assert tr.t(lbl_key) == "Otomatik — Ses Aktif"
    assert en.t(lbl_key) == "Auto — Audio Active"
    assert desc_key == "ai_action_desc_audio_active"


def test_nle_format_sync_across_rough_cut_ai_edit_and_settings(tmp_path: Path) -> None:
    assert normalize_editor_format("premiere") == "premiere"
    assert normalize_editor_format("both") == "both"
    assert normalize_editor_format("invalid") == "davinci"

    settings_file = tmp_path / "user_settings.json"
    with mock.patch("ui.SETTINGS_FILE", settings_file):
        st = UserSettings(ui_lang="tr", editor_format="premiere")
        st.save()
        reloaded = UserSettings.load()
        assert reloaded.editor_format == "premiere"

    # If PySide6 is installed, also verify real HUD widget & SettingsDialog sync offscreen
    try:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.app import KlipTaktWindow
        from ui.settings_dialog import SettingsDialog
    except ImportError:
        return

    app = QApplication.instance() or QApplication([])
    assert app is not None

    with mock.patch("ui.SETTINGS_FILE", settings_file):
        win = KlipTaktWindow()
        try:
            # Startup loads saved 'premiere' into both Rough Cut and AI Edit selectors
            assert win.btns_rough_editor["premiere"].property("active") == "true"
            assert win.btns_ai_editor["premiere"].property("active") == "true"

            # Switching in AI Edit syncs Rough Cut & persists
            win._set_editor_format("both")
            assert win.settings.editor_format == "both"
            assert win.btns_rough_editor["both"].property("active") == "true"
            assert win.btns_ai_editor["both"].property("active") == "true"

            # Switching in Rough Cut syncs AI Edit & persists
            win._set_rough_editor("davinci")
            assert win.settings.editor_format == "davinci"
            assert win.btns_rough_editor["davinci"].property("active") == "true"
            assert win.btns_ai_editor["davinci"].property("active") == "true"

            # SettingsDialog reads and updates shared state cleanly
            dlg = SettingsDialog(win.settings, win.i18n, parent=win)
            try:
                assert dlg.combo_editor.currentData() == "davinci"
                idx_p = dlg.combo_editor.findData("premiere")
                assert idx_p >= 0
                dlg.combo_editor.setCurrentIndex(idx_p)
                dlg._on_save()
            finally:
                dlg.close()

            win._retranslate_ui()
            assert win.settings.editor_format == "premiere"
            assert win.btns_rough_editor["premiere"].property("active") == "true"
            assert win.btns_ai_editor["premiere"].property("active") == "true"

            # Also verify live action guard updates on media inspect & clear
            assert win.box_ai_action_placeholder.isEnabled() is False
            assert win.btns_ai_action_placeholder["off"].property("active") == "true"

            fake_video = tmp_path / "game_rec.mp4"
            fake_video.write_bytes(b"0")
            win.current_video = fake_video
            win._on_media_inspected(
                str(fake_video),
                {"video": {"sure_sn": 60.0, "dosya_boyutu_mb": 10.0, "cozunurluk": "1920x1080"}},
                {
                    "mikrofon_kanal_no": 1,
                    "oyun_kanal_no": 2,
                    "onerilen_ikincil_kanal_no": None,
                    "kanallar": [{"kanal_no": 1, "ad": "Mic"}, {"kanal_no": 2, "ad": "Game"}],
                },
                "",
            )
            assert win.btns_ai_action_placeholder["auto"].property("active") == "true"
            assert win.btns_ai_action_placeholder["auto"].text() == "Otomatik — Ses Aktif"

            win._clear_video()
            assert win.btns_ai_action_placeholder["off"].property("active") == "true"
        finally:
            win.close()


def test_shorts_middle_card_switches_between_framing_and_game_profile(tmp_path: Path) -> None:
    assert resolve_shorts_middle_card_mode("story") == "framing"
    assert resolve_shorts_middle_card_mode("montage") == "game_profile"
    assert resolve_shorts_middle_card_mode(None) == "framing"

    tr = I18n("tr")
    en = I18n("en")
    assert tr.t("shorts_param_game_profile_title") == "Oyun Profili"
    assert en.t("shorts_param_game_profile_title") == "Game Profile"

    try:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.app import KlipTaktWindow
    except ImportError:
        return

    app = QApplication.instance() or QApplication([])
    assert app is not None

    settings_file = tmp_path / "user_settings.json"
    with mock.patch("ui.SETTINGS_FILE", settings_file):
        UserSettings(ui_lang="tr", shorts_style="story", shorts_wizard_completed=True).save()
        win = KlipTaktWindow()
        try:
            win.show()
            win._switch_mode("shorts")

            # Story mode -> Smart Framing page active, Game Profile hidden
            assert win.shorts_mid_stack.currentWidget() is win.shorts_framing_page
            assert win.shorts_framing_page.isVisible() is True
            assert win.shorts_game_profile_page.isVisible() is False

            # Switch to Montage -> Game Profile page active, Smart Framing hidden
            win._set_shorts_style("montage")
            assert win.shorts_mid_stack.currentWidget() is win.shorts_game_profile_page
            assert win.shorts_game_profile_page.isVisible() is True
            assert win.shorts_framing_page.isVisible() is False

            # Switch back to Story -> Smart Framing visible again
            win._set_shorts_style("story")
            assert win.shorts_mid_stack.currentWidget() is win.shorts_framing_page
            assert win.shorts_framing_page.isVisible() is True
            assert win.shorts_game_profile_page.isVisible() is False
        finally:
            win.close()


def test_montage_game_profile_sync_across_shorts_and_settings(tmp_path: Path) -> None:
    assert normalize_montage_game_profile("generic") == "generic"
    assert normalize_montage_game_profile("war_thunder") == "war_thunder"
    assert normalize_montage_game_profile("unknown") == "generic"

    settings_file = tmp_path / "user_settings.json"
    with mock.patch("ui.SETTINGS_FILE", settings_file):
        UserSettings(
            ui_lang="tr",
            shorts_style="montage",
            montage_game_profile="war_thunder",
            shorts_wizard_completed=True,
        ).save()
        reloaded = UserSettings.load()
        assert reloaded.montage_game_profile == "war_thunder"

    try:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.app import KlipTaktWindow
        from ui.settings_dialog import SettingsDialog
    except ImportError:
        return

    app = QApplication.instance() or QApplication([])
    assert app is not None

    with mock.patch("ui.SETTINGS_FILE", settings_file):
        win = KlipTaktWindow()
        try:
            # Startup loads persisted 'war_thunder'
            assert win.btns_shorts_game_profile["war_thunder"].property("active") == "true"

            # Changing in Shorts tab updates settings and SettingsDialog reads it
            win._set_montage_game_profile("generic")
            assert win.settings.montage_game_profile == "generic"
            assert win.btns_shorts_game_profile["generic"].property("active") == "true"

            dlg = SettingsDialog(win.settings, win.i18n, parent=win)
            try:
                assert dlg.combo_montage_game_profile.currentData() == "generic"
                idx_wt = dlg.combo_montage_game_profile.findData("war_thunder")
                assert idx_wt >= 0
                dlg.combo_montage_game_profile.setCurrentIndex(idx_wt)
                dlg._on_save()
            finally:
                dlg.close()

            # SettingsDialog save syncs back to Shorts tab cleanly
            win._retranslate_ui()
            assert win.settings.montage_game_profile == "war_thunder"
            assert win.btns_shorts_game_profile["war_thunder"].property("active") == "true"
        finally:
            win.close()


def test_hud_ai_status_badge_gemini_and_ollama_states() -> None:
    tr = I18n("tr")
    en = I18n("en")

    # 1) Gemini with API key -> simplified green 'Gemini Bağlı' / 'Gemini Connected'
    status, lbl_key, lbl_kw, tip_key, tip_kw = resolve_ai_status_badge(
        shorts_wizard_completed=True,
        shorts_engine="gemini",
        ollama_model="qwen2.5:7b",
        gemini_model="gemini-3.5-flash-lite",
        has_gemini_key=True,
    )
    assert status == "gemini"
    assert tr.t(lbl_key, **lbl_kw) == "Gemini Bağlı"
    assert en.t(lbl_key, **lbl_kw) == "Gemini Connected"
    assert "gemini-3.5-flash-lite" in tr.t(tip_key, **tip_kw)

    # 2) Gemini without API key -> amber warning 'Gemini (Anahtar Yok)' / 'Gemini (No Key)'
    status, lbl_key, lbl_kw, tip_key, tip_kw = resolve_ai_status_badge(
        shorts_wizard_completed=True,
        shorts_engine="gemini",
        ollama_model="qwen2.5:7b",
        gemini_model="gemini-3.5-flash-lite",
        has_gemini_key=False,
    )
    assert status == "warn"
    assert tr.t(lbl_key, **lbl_kw) == "Gemini (Anahtar Yok)"
    assert en.t(lbl_key, **lbl_kw) == "Gemini (No Key)"

    # 3) Ollama -> keeps model name in pill
    status, lbl_key, lbl_kw, _, _ = resolve_ai_status_badge(
        shorts_wizard_completed=True,
        shorts_engine="ollama",
        ollama_model="qwen2.5:7b",
        gemini_model="gemini-3.5-flash-lite",
        has_gemini_key=False,
    )
    assert status == "ollama"
    assert tr.t(lbl_key, **lbl_kw) == "Lokal AI (qwen2.5:7b)"
    assert en.t(lbl_key, **lbl_kw) == "Local AI (qwen2.5:7b)"

    # 4) Fast / wizard not completed -> AI Off
    status, lbl_key, lbl_kw, _, _ = resolve_ai_status_badge(
        shorts_wizard_completed=False,
        shorts_engine="fast",
        ollama_model="qwen2.5:7b",
        gemini_model="gemini-3.5-flash-lite",
        has_gemini_key=False,
    )
    assert status == "off"
    assert tr.t(lbl_key, **lbl_kw) == "AI Kapalı"
    assert en.t(lbl_key, **lbl_kw) == "AI Off"
