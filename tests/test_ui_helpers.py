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
    is_probe_vfr,
    normalize_editor_format,
    normalize_montage_game_profile,
    normalize_rough_mode,
    resolve_ai_action_guard_state,
    resolve_ai_status_badge,
    resolve_drop_mode_transition,
    resolve_multiclip_timeline_format,
    resolve_shorts_middle_card_mode,
)


def test_app_version_and_settings_backwards_compat(tmp_path: Path) -> None:
    import struct

    assert APP_VERSION == "v1.5.1"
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


def test_hide_multiclip_order_tip_default_and_persistence(tmp_path: Path) -> None:
    default_cfg = UserSettings()
    assert default_cfg.hide_multiclip_order_tip is False

    settings_file = tmp_path / "user_settings.json"
    with mock.patch("ui.SETTINGS_FILE", settings_file):
        UserSettings(hide_multiclip_order_tip=True).save()
        reloaded = UserSettings.load()
        assert reloaded.hide_multiclip_order_tip is True


def test_drop_mode_auto_switch_single_to_multi(tmp_path: Path) -> None:
    assert normalize_rough_mode("single") == "single"
    assert normalize_rough_mode("multi") == "multi"
    assert normalize_rough_mode("invalid") == "single"

    # 1 file in single mode stays single
    assert resolve_drop_mode_transition("single", 1) == "single"
    # 2+ files in single mode automatically switch to multi
    assert resolve_drop_mode_transition("single", 2) == "multi"
    assert resolve_drop_mode_transition("single", 5) == "multi"
    # Already in multi stays multi
    assert resolve_drop_mode_transition("multi", 1) == "multi"
    assert resolve_drop_mode_transition("multi", 3) == "multi"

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
    f1 = tmp_path / "clip1.mp4"
    f2 = tmp_path / "clip2.mp4"
    f1.write_bytes(b"a")
    f2.write_bytes(b"b")

    with mock.patch("ui.SETTINGS_FILE", settings_file):
        UserSettings(ui_lang="tr", hide_multiclip_order_tip=True).save()
        win = KlipTaktWindow()
        try:
            assert win.rough_mode == "single"
            with mock.patch.object(win, "_load_multi_video_paths") as mock_load:
                win._on_multiple_files_dropped([str(f1), str(f2)])
                assert win.rough_mode == "multi"
                assert win.btns_rough_mode["multi"].property("active") == "true"
                mock_load.assert_called_once()
        finally:
            win.close()


def test_multiclip_first_clip_timeline_format_policy(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    from core.media_info import ClipMeta

    c_4k = ClipMeta(
        path=tmp_path / "c1.mp4",
        filename="c1.mp4",
        duration_sec=12.0,
        width=3840,
        height=2160,
        fps=60.0,
        fps_num=60,
        fps_den=1,
        audio_track_count=1,
        creation_time=datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc),
        creation_time_source="metadata",
    )
    c_1080 = ClipMeta(
        path=tmp_path / "c2.mp4",
        filename="c2.mp4",
        duration_sec=10.0,
        width=1920,
        height=1080,
        fps=30.0,
        fps_num=30,
        fps_den=1,
        audio_track_count=1,
        creation_time=datetime(2026, 1, 1, 10, 2, 0, tzinfo=timezone.utc),
        creation_time_source="metadata",
    )

    # Not customized: switching 1st clip from 4K60 to 1080p30 updates format to 1080p30
    auto_fmt = resolve_multiclip_timeline_format(
        [c_1080, c_4k],
        current_width=3840,
        current_height=2160,
        current_fps=60.0,
        user_customized=False,
    )
    assert auto_fmt == (1920, 1080, 30.0)

    # User customized: switching 1st clip preserves user's custom 2560x1440 @ 24fps
    kept_fmt = resolve_multiclip_timeline_format(
        [c_1080, c_4k],
        current_width=2560,
        current_height=1440,
        current_fps=24.0,
        user_customized=True,
    )
    assert kept_fmt == (2560, 1440, 24.0)

    try:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.multiclip_dialog import MultiClipOrderDialog
    except ImportError:
        return

    app = QApplication.instance() or QApplication([])
    assert app is not None

    settings_file = tmp_path / "user_settings.json"
    with mock.patch("ui.SETTINGS_FILE", settings_file):
        settings = UserSettings(ui_lang="tr", hide_multiclip_order_tip=False)
        i18n = I18n("tr")
        dlg = MultiClipOrderDialog(
            clips=[c_4k, c_1080],
            timeline_width=3840,
            timeline_height=2160,
            timeline_fps=60.0,
            user_customized_format=False,
            settings=settings,
            i18n=i18n,
        )
        try:
            assert (dlg.timeline_width, dlg.timeline_height, dlg.timeline_fps) == (3840, 2160, 60.0)

            # Move 2nd clip (1080p30) up to 1st -> auto-updates format because not customized
            dlg._move_clip(1, -1)
            assert dlg.clips[0].filename == "c2.mp4"
            assert (dlg.timeline_width, dlg.timeline_height, dlg.timeline_fps) == (1920, 1080, 30.0)

            # User manually picks 2560x1440 and 24 fps
            idx_res = next(
                (i for i in range(dlg.combo_res.count()) if dlg.combo_res.itemData(i) == (2560, 1440)),
                -1,
            )
            idx_fps = next(
                (i for i in range(dlg.combo_fps.count()) if abs(float(dlg.combo_fps.itemData(i)) - 24.0) <= 0.02),
                -1,
            )
            assert idx_res >= 0 and idx_fps >= 0
            dlg.combo_res.setCurrentIndex(idx_res)
            dlg.combo_fps.setCurrentIndex(idx_fps)
            assert dlg.user_customized_format is True

            # Move 4K clip back to 1st -> user's manual selection MUST be preserved
            dlg._move_clip(1, -1)
            assert dlg.clips[0].filename == "c1.mp4"
            assert (dlg.timeline_width, dlg.timeline_height, dlg.timeline_fps) == (2560, 1440, 24.0)

            # Toggle "Bir daha gösterme" checkbox and confirm -> persisted to UserSettings
            assert dlg.chk_hide_tip.isVisible() or not settings.hide_multiclip_order_tip
            dlg.chk_hide_tip.setChecked(True)
            dlg._on_confirm()
            assert settings.hide_multiclip_order_tip is True
            assert UserSettings.load().hide_multiclip_order_tip is True
        finally:
            dlg.close()


def test_multiclip_locale_keys_present_in_all_five_languages() -> None:
    import json

    required_keys = [
        "rough_param_mode_title",
        "rough_mode_single",
        "rough_mode_multi",
        "rough_mode_desc_single",
        "rough_mode_desc_multi",
        "drop_title_multi",
        "drop_subtitle_multi",
        "dialog_select_videos_multi",
        "probing_multiclip",
        "multiclip_summary_fmt",
        "multiclip_mixed_format_badge",
        "multiclip_btn_order_format",
        "multiclip_btn_add_clips",
        "multiclip_dialog_title",
        "multiclip_order_tip_text",
        "multiclip_hide_tip_checkbox",
        "multiclip_lbl_resolution",
        "multiclip_lbl_fps",
        "multiclip_btn_sort_time",
        "multiclip_btn_sort_name",
        "multiclip_btn_confirm",
        "multiclip_dialog_summary_fmt",
        "multiclip_progress_prefix",
        "done_multi_rough_cut",
        "done_multi_rough_cut_skipped",
        "info_multi_rough_cut",
        "info_single_only_tab_hint",
    ]
    locales_dir = Path(__file__).resolve().parent.parent / "locales"
    for lang in ("tr", "en", "de", "ru", "zh"):
        data = json.loads((locales_dir / f"{lang}.json").read_text(encoding="utf-8"))
        for key in required_keys:
            assert key in data and isinstance(data[key], str) and data[key].strip(), (
                f"Missing or empty key '{key}' in locales/{lang}.json"
            )


def test_vfr_warning_badge_single_and_multiclip_ui(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    from core.media_info import ClipMeta

    assert is_probe_vfr(None) is False
    assert is_probe_vfr({}) is False
    assert is_probe_vfr({"video": {"is_vfr": False}}) is False
    assert is_probe_vfr({"video": {"is_vfr": True}}) is True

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
    vid = tmp_path / "shadowplay_vfr.mp4"
    vid.write_bytes(b"0")

    with mock.patch("ui.SETTINGS_FILE", settings_file):
        UserSettings(ui_lang="tr").save()
        win = KlipTaktWindow()
        try:
            assert win.lbl_vfr_warning.isHidden() is True
            assert win.lbl_multi_vfr_warning.isHidden() is True

            # Single VFR video shows non-blocking warning badge
            win.current_video = vid
            win._on_media_inspected(
                str(vid),
                {
                    "video": {
                        "sure_sn": 600.0,
                        "dosya_boyutu_mb": 250.0,
                        "cozunurluk": "1920x1080",
                        "is_vfr": True,
                    }
                },
                {"mikrofon_kanal_no": 1, "oyun_kanal_no": 1, "kanallar": [{"kanal_no": 1}]},
                "",
            )
            assert win.lbl_vfr_warning.isHidden() is False
            assert "VFR" in win.lbl_vfr_warning.text()
            assert win.btn_start.isEnabled() is True

            # Switching to CFR hides the badge
            win._on_media_inspected(
                str(vid),
                {
                    "video": {
                        "sure_sn": 600.0,
                        "dosya_boyutu_mb": 250.0,
                        "cozunurluk": "1920x1080",
                        "is_vfr": False,
                    }
                },
                {"mikrofon_kanal_no": 1, "oyun_kanal_no": 1, "kanallar": [{"kanal_no": 1}]},
                "",
            )
            assert win.lbl_vfr_warning.isHidden() is True

            # Clear video also hides the badge
            win.lbl_vfr_warning.setVisible(True)
            win._clear_video()
            assert win.lbl_vfr_warning.isHidden() is True

            # Multi-clip summary card displays VFR warning when any clip has is_vfr=True
            c_cfr = ClipMeta(
                path=tmp_path / "a.mp4",
                filename="a.mp4",
                duration_sec=10.0,
                width=1920,
                height=1080,
                fps=60.0,
                fps_num=60,
                fps_den=1,
                audio_track_count=1,
                creation_time=datetime(2026, 1, 1, 10, 0, 0, tzinfo=timezone.utc),
                creation_time_source="metadata",
                is_vfr=False,
            )
            c_vfr = ClipMeta(
                path=tmp_path / "b.mp4",
                filename="b.mp4",
                duration_sec=15.0,
                width=1920,
                height=1080,
                fps=60.0,
                fps_num=60,
                fps_den=1,
                audio_track_count=1,
                creation_time=datetime(2026, 1, 1, 10, 1, 0, tzinfo=timezone.utc),
                creation_time_source="metadata",
                is_vfr=True,
            )
            win.multi_clips = [c_cfr, c_vfr]
            win._refresh_multi_summary_card()
            assert win.lbl_multi_vfr_warning.isHidden() is False

            win.multi_clips = [c_cfr]
            win._refresh_multi_summary_card()
            assert win.lbl_multi_vfr_warning.isHidden() is True

            win.multi_clips = [c_vfr]
            win._refresh_multi_summary_card()
            win._clear_multi_clips()
            assert win.lbl_multi_vfr_warning.isHidden() is True
        finally:
            win.close()


def test_win11_launcher_scripts_and_version_sync() -> None:
    root = Path(__file__).resolve().parent.parent

    baslat_cmd = root / "baslat.cmd"
    assert baslat_cmd.is_file()
    cmd_txt = baslat_cmd.read_text(encoding="utf-8")
    assert ".venv\\Scripts\\pythonw.exe" in cmd_txt
    assert "ui\\app.py" in cmd_txt
    assert "wscript" not in cmd_txt.lower()
    assert ".vbs" not in cmd_txt.lower()

    kurulum_bat = (root / "kurulum.bat").read_text(encoding="utf-8")
    assert "KlipTakt.lnk" in kurulum_bat
    assert ".venv\\Scripts\\pythonw.exe" in kurulum_bat
    assert "ui\\app.py" in kurulum_bat
    assert "assets\\kliptakt.ico" in kurulum_bat
    assert "baslat.cmd" in kurulum_bat
    assert "pyinstaller" not in kurulum_bat.lower()

    # Linux scripts preserved intact
    assert (root / "install_linux.sh").is_file()
    assert (root / "run_linux.sh").is_file()

    # Version sync across app docstring and ROADMAP.txt
    app_head = (root / "ui" / "app.py").read_text(encoding="utf-8")[:400]
    assert "v1.5.1" in app_head
    roadmap = root / "ROADMAP.txt"
    if roadmap.is_file():
        assert "v1.5.1" in roadmap.read_text(encoding="utf-8")
