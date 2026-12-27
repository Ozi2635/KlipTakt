"""4-Card Dark-Glass Settings Dialog (matching HUD Phase 1 card language):
1) General & Output: UI Language, NLE Output Format, Default Output Folder (+ collapsible advanced cut/shorts)
2) Speech & Transcript (Whisper): Spoken Language, Whisper Model, Hardware, Custom Terms
3) AI Engine (Ollama & Gemini): Active Engine, Ollama URL & Model, Gemini API Key + editable Model + Fetch button
4) Cache & Maintenance: .cache JSON size, Clear Analysis Cache (preserves thumbs/), Open Logs Folder
"""

from __future__ import annotations

import os

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core import CACHE_DIR
from core.logging_utils import DIAG_LOG_PATH
from core.rough_cut import CUT_PROFILES
from ui import (
    APP_ICON_PATH,
    DEFAULT_GEMINI_UI_MODELS,
    DEFAULT_OLLAMA_UI_MODELS,
    WHISPER_MODEL_CHOICES,
    I18n,
    UserSettings,
    clear_analysis_cache,
    fetch_gemini_text_models,
    get_analysis_cache_stats,
    normalize_editor_format,
    normalize_montage_game_profile,
    normalize_shorts_video_encoder,
)
from ui.shorts_wizard import ShortsWizardDialog


class GeminiModelsFetchThread(QThread):
    """Background thread to list accessible Gemini text models without freezing the UI."""

    fetched = Signal(list, str)

    def __init__(self, api_key: str) -> None:
        super().__init__()
        self.api_key = api_key

    def run(self) -> None:
        try:
            models = fetch_gemini_text_models(self.api_key)
            self.fetched.emit(models, "")
        except Exception as exc:
            self.fetched.emit([], str(exc))


class SettingsDialog(QDialog):
    """4-card dark-glass settings window with wide horizontal room for all 5 locales."""

    def __init__(self, settings: UserSettings, i18n: I18n, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.i18n = i18n
        self.language_changed = False
        self._fetch_thread: GeminiModelsFetchThread | None = None

        self.setWindowTitle(self.i18n.t("settings_window_title"))
        if APP_ICON_PATH.is_file():
            self.setWindowIcon(QIcon(str(APP_ICON_PATH)))
        self.setMinimumWidth(680)
        self.setMinimumHeight(600)
        self.resize(740, 660)
        self.setModal(True)

        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 18, 22, 18)
        outer.setSpacing(14)

        scroll = QScrollArea()
        scroll.setObjectName("HudScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(2, 6, 8, 6)
        lay.setSpacing(14)

        # ==================== CARD 1: GENERAL & OUTPUT ====================
        card_gen = self._make_card(self.i18n.t("card_general_output_title"), lay)
        form_gen = QFormLayout()
        form_gen.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form_gen.setHorizontalSpacing(18)
        form_gen.setVerticalSpacing(10)

        self.combo_ui_lang = QComboBox()
        self.combo_ui_lang.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for code, key in (
            ("tr", "lang_tr"),
            ("en", "lang_en"),
            ("de", "lang_de"),
            ("ru", "lang_ru"),
            ("zh", "lang_zh"),
        ):
            self.combo_ui_lang.addItem(self.i18n.t(key), code)
        self._select_combo_data(self.combo_ui_lang, self.settings.ui_lang)
        form_gen.addRow(self.i18n.t("lbl_ui_lang"), self.combo_ui_lang)

        self.combo_editor = QComboBox()
        self.combo_editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for code, key in (
            ("davinci", "editor_davinci"),
            ("premiere", "editor_premiere"),
            ("both", "editor_both"),
        ):
            self.combo_editor.addItem(self.i18n.t(key), code)
        self._select_combo_data(
            self.combo_editor, normalize_editor_format(self.settings.editor_format)
        )
        form_gen.addRow(self.i18n.t("lbl_editor"), self.combo_editor)

        out_row = QHBoxLayout()
        self.edit_output_dir = QLineEdit(str(self.settings.resolved_output_dir()))
        self.edit_output_dir.setReadOnly(True)
        out_row.addWidget(self.edit_output_dir, 1)

        btn_browse = QPushButton(self.i18n.t("btn_browse"))
        btn_browse.setObjectName("SecondaryBtn")
        btn_browse.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_browse.clicked.connect(self._on_browse_output)
        out_row.addWidget(btn_browse)
        form_gen.addRow(self.i18n.t("lbl_output_dir"), out_row)

        self.combo_shorts_encoder = QComboBox()
        self.combo_shorts_encoder.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.combo_shorts_encoder.addItem(self.i18n.t("shorts_enc_auto"), "auto")
        self.combo_shorts_encoder.addItem(self.i18n.t("shorts_enc_cpu"), "cpu")
        self._select_combo_data(
            self.combo_shorts_encoder,
            normalize_shorts_video_encoder(self.settings.shorts_video_encoder),
        )
        form_gen.addRow(self.i18n.t("lbl_shorts_video_encoder"), self.combo_shorts_encoder)

        card_gen.addLayout(form_gen)

        # Collapsible Advanced Rough Cut & Shorts Options (keeps all existing keys accessible)
        self.btn_toggle_adv = QPushButton(self.i18n.t("btn_advanced_closed"))
        self.btn_toggle_adv.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_adv.setStyleSheet(
            "QPushButton { background: transparent; color: #38BDF8; border: none; "
            "text-align: left; font-weight: 600; padding: 4px 0px; }"
            "QPushButton:hover { color: #7DD3FC; }"
        )
        self.btn_toggle_adv.clicked.connect(self._toggle_advanced)
        card_gen.addWidget(self.btn_toggle_adv)

        self.adv_container = QWidget()
        self.adv_container.setVisible(False)
        adv_lay = QVBoxLayout(self.adv_container)
        adv_lay.setContentsMargins(6, 4, 4, 4)
        adv_lay.setSpacing(10)

        adv_form = QFormLayout()
        adv_form.setHorizontalSpacing(18)
        adv_form.setVerticalSpacing(8)

        self.combo_profile = QComboBox()
        for code, key in (
            ("tight", "profile_tight"),
            ("balanced", "profile_balanced"),
            ("relaxed", "profile_relaxed"),
        ):
            self.combo_profile.addItem(self.i18n.t(key), code)
        self._select_combo_data(self.combo_profile, self.settings.cut_profile)
        self.combo_profile.currentIndexChanged.connect(self._on_profile_changed)
        adv_form.addRow(self.i18n.t("lbl_cut_profile"), self.combo_profile)

        self.combo_shorts_style = QComboBox()
        self.combo_shorts_style.addItem(self.i18n.t("shorts_style_story"), "story")
        self.combo_shorts_style.addItem(self.i18n.t("shorts_style_montage"), "montage")
        self._select_combo_data(self.combo_shorts_style, self.settings.shorts_style)
        adv_form.addRow(self.i18n.t("lbl_shorts_style"), self.combo_shorts_style)

        self.combo_montage_game_profile = QComboBox()
        self.combo_montage_game_profile.addItem(self.i18n.t("game_profile_generic"), "generic")
        self.combo_montage_game_profile.addItem(
            self.i18n.t("game_profile_war_thunder"), "war_thunder"
        )
        self._select_combo_data(
            self.combo_montage_game_profile,
            normalize_montage_game_profile(self.settings.montage_game_profile),
        )
        adv_form.addRow(
            self.i18n.t("lbl_montage_game_profile"), self.combo_montage_game_profile
        )

        self.combo_framing_mode = QComboBox()
        self.combo_framing_mode.addItem(self.i18n.t("shorts_framing_menu_center"), "center")
        self.combo_framing_mode.addItem(self.i18n.t("shorts_framing_menu_podcast"), "podcast")
        self.combo_framing_mode.addItem(
            self.i18n.t("shorts_framing_menu_split_facecam"), "split_facecam"
        )
        self._select_combo_data(self.combo_framing_mode, self.settings.framing_mode)
        adv_form.addRow(self.i18n.t("lbl_shorts_framing"), self.combo_framing_mode)

        self.combo_shorts_output = QComboBox()
        for code in (
            "mp4_only",
            "mp4_davinci",
            "mp4_premiere",
            "davinci_only",
            "premiere_only",
        ):
            self.combo_shorts_output.addItem(self.i18n.t(f"shorts_out_menu_{code}"), code)
        self._select_combo_data(self.combo_shorts_output, self.settings.shorts_output_mode)
        adv_form.addRow(self.i18n.t("lbl_shorts_output"), self.combo_shorts_output)

        self.sp_margin_v = QSpinBox()
        self.sp_margin_v.setRange(100, 1300)
        self.sp_margin_v.setSingleStep(20)
        self.sp_margin_v.setValue(int(self.settings.subtitle_margin_v))
        adv_form.addRow(self.i18n.t("lbl_margin_v"), self.sp_margin_v)
        adv_lay.addLayout(adv_form)

        self.chk_custom_cut = QCheckBox(self.i18n.t("chk_use_custom"))
        self.chk_custom_cut.setChecked(self.settings.use_custom_cut)
        self.chk_custom_cut.toggled.connect(self._update_adv_spin_enabled)
        adv_lay.addWidget(self.chk_custom_cut)

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(8)
        self.sp_pad_start = self._make_dspin(0.0, 5.0, 0.05, self.settings.custom_pad_start)
        self.sp_pad_end = self._make_dspin(0.0, 5.0, 0.05, self.settings.custom_pad_end)
        self.sp_max_silence = self._make_dspin(0.3, 25.0, 0.25, self.settings.custom_max_silence)
        self.sp_merge_gap = self._make_dspin(0.2, 25.0, 0.25, self.settings.custom_merge_gap)
        self.sp_action_pre = self._make_dspin(0.0, 30.0, 0.5, self.settings.custom_action_pre)
        self.sp_action_post = self._make_dspin(0.0, 30.0, 0.5, self.settings.custom_action_post)
        self.sp_control_max = self._make_dspin(15.0, 300.0, 5.0, self.settings.custom_control_max)

        for idx, (lbl_key, spin) in enumerate(
            [
                ("adv_pad_start", self.sp_pad_start),
                ("adv_pad_end", self.sp_pad_end),
                ("adv_max_silence", self.sp_max_silence),
                ("adv_merge_gap", self.sp_merge_gap),
                ("adv_action_pre", self.sp_action_pre),
                ("adv_action_post", self.sp_action_post),
                ("adv_control_max", self.sp_control_max),
            ]
        ):
            lbl = QLabel(self.i18n.t(lbl_key))
            lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")
            grid.addWidget(lbl, idx // 2, (idx % 2) * 2)
            grid.addWidget(spin, idx // 2, (idx % 2) * 2 + 1)

        adv_lay.addLayout(grid)
        card_gen.addWidget(self.adv_container)
        if not self.settings.use_custom_cut:
            self._sync_spins_from_profile(str(self.combo_profile.currentData() or "relaxed"))
        self._update_adv_spin_enabled()

        # ==================== CARD 2: SPEECH & TRANSCRIPT (WHISPER) ====================
        card_speech = self._make_card(self.i18n.t("card_speech_whisper_title"), lay)
        form_speech = QFormLayout()
        form_speech.setHorizontalSpacing(18)
        form_speech.setVerticalSpacing(10)

        self.combo_speech_lang = QComboBox()
        self.combo_speech_lang.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for code, key in (
            ("auto", "lang_auto"),
            ("tr", "lang_tr"),
            ("en", "lang_en"),
            ("de", "lang_de"),
            ("ru", "lang_ru"),
            ("zh", "lang_zh"),
        ):
            self.combo_speech_lang.addItem(self.i18n.t(key), code)
        self._select_combo_data(self.combo_speech_lang, self.settings.speech_lang)
        form_speech.addRow(self.i18n.t("lbl_speech_lang"), self.combo_speech_lang)

        self.combo_whisper_model = QComboBox()
        self.combo_whisper_model.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for wm in WHISPER_MODEL_CHOICES:
            self.combo_whisper_model.addItem(wm, wm)
        cur_wm = (self.settings.whisper_model or "large-v3").strip()
        if self.combo_whisper_model.findData(cur_wm) < 0:
            self.combo_whisper_model.addItem(cur_wm, cur_wm)
        self._select_combo_data(self.combo_whisper_model, cur_wm)
        form_speech.addRow(self.i18n.t("lbl_whisper_model"), self.combo_whisper_model)

        self.combo_hardware = QComboBox()
        self.combo_hardware.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for code, key in (
            ("auto", "hw_auto"),
            ("cuda", "hw_cuda"),
            ("cpu", "hw_cpu"),
        ):
            self.combo_hardware.addItem(self.i18n.t(key), code)
        self._select_combo_data(self.combo_hardware, self.settings.hardware)
        form_speech.addRow(self.i18n.t("lbl_hardware"), self.combo_hardware)

        self.edit_initial_prompt = QLineEdit(self.settings.initial_prompt)
        self.edit_initial_prompt.setPlaceholderText(self.i18n.t("placeholder_initial_prompt"))
        form_speech.addRow(self.i18n.t("lbl_initial_prompt"), self.edit_initial_prompt)
        card_speech.addLayout(form_speech)

        # ==================== CARD 3: AI ENGINE (OLLAMA & GEMINI) ====================
        card_ai = self._make_card(self.i18n.t("card_ai_engine_title"), lay)
        form_ai = QFormLayout()
        form_ai.setHorizontalSpacing(18)
        form_ai.setVerticalSpacing(10)

        eng_row = QHBoxLayout()
        self.combo_ai_engine = QComboBox()
        self.combo_ai_engine.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.combo_ai_engine.addItem(self.i18n.t("opt_ollama_title"), "ollama")
        self.combo_ai_engine.addItem(self.i18n.t("opt_gemini_title"), "gemini")
        self.combo_ai_engine.addItem(self.i18n.t("engine_short_fast"), "fast")
        self._select_combo_data(self.combo_ai_engine, self.settings.shorts_engine)
        eng_row.addWidget(self.combo_ai_engine, 1)

        btn_wiz = QPushButton(self.i18n.t("btn_open_wizard"))
        btn_wiz.setObjectName("AccentBtn")
        btn_wiz.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_wiz.clicked.connect(self._open_shorts_wizard)
        eng_row.addWidget(btn_wiz)
        form_ai.addRow(self.i18n.t("lbl_active_ai_engine"), eng_row)

        self.edit_ollama_url = QLineEdit(
            self.settings.ollama_url or "http://127.0.0.1:11434"
        )
        form_ai.addRow(self.i18n.t("lbl_ollama_url"), self.edit_ollama_url)

        self.combo_ollama_model = QComboBox()
        self.combo_ollama_model.setEditable(True)
        self.combo_ollama_model.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for om in DEFAULT_OLLAMA_UI_MODELS:
            self.combo_ollama_model.addItem(om, om)
        cur_om = (self.settings.ollama_model or "qwen2.5:7b").strip()
        if cur_om and self.combo_ollama_model.findText(cur_om) < 0:
            self.combo_ollama_model.addItem(cur_om, cur_om)
        self.combo_ollama_model.setCurrentText(cur_om)
        form_ai.addRow(self.i18n.t("lbl_ollama_model"), self.combo_ollama_model)

        self.edit_gemini_key = QLineEdit(self.settings.gemini_api_key)
        self.edit_gemini_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_gemini_key.setPlaceholderText(self.i18n.t("placeholder_gemini_key"))
        form_ai.addRow(self.i18n.t("lbl_gemini_key"), self.edit_gemini_key)

        gm_row = QHBoxLayout()
        self.combo_gemini_model = QComboBox()
        self.combo_gemini_model.setEditable(True)
        self.combo_gemini_model.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for gm in DEFAULT_GEMINI_UI_MODELS:
            self.combo_gemini_model.addItem(gm, gm)
        cur_gm = (self.settings.gemini_model or DEFAULT_GEMINI_UI_MODELS[0]).strip()
        if cur_gm and self.combo_gemini_model.findText(cur_gm) < 0:
            self.combo_gemini_model.insertItem(0, cur_gm, cur_gm)
        self.combo_gemini_model.setCurrentText(cur_gm)
        gm_row.addWidget(self.combo_gemini_model, 1)

        self.btn_fetch_gemini_models = QPushButton(self.i18n.t("btn_fetch_models"))
        self.btn_fetch_gemini_models.setObjectName("SecondaryBtn")
        self.btn_fetch_gemini_models.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_fetch_gemini_models.clicked.connect(self._on_fetch_gemini_models)
        gm_row.addWidget(self.btn_fetch_gemini_models)
        form_ai.addRow(self.i18n.t("lbl_gemini_model"), gm_row)

        self.lbl_gemini_fetch_status = QLabel("")
        self.lbl_gemini_fetch_status.setStyleSheet("color: #94A3B8; font-size: 11.5px;")
        self.lbl_gemini_fetch_status.setWordWrap(True)
        card_ai.addLayout(form_ai)
        card_ai.addWidget(self.lbl_gemini_fetch_status)

        # ==================== CARD 4: CACHE & MAINTENANCE ====================
        card_cache = self._make_card(self.i18n.t("card_cache_maint_title"), lay)
        cache_top = QHBoxLayout()
        cache_lbl_title = QLabel(self.i18n.t("lbl_cache_stats_title"))
        cache_lbl_title.setStyleSheet("color: #CBD5E1; font-weight: 600;")
        cache_top.addWidget(cache_lbl_title)
        self.lbl_cache_stats = QLabel()
        self.lbl_cache_stats.setStyleSheet("color: #7DD3FC; font-weight: 600;")
        cache_top.addWidget(self.lbl_cache_stats)
        cache_top.addStretch(1)
        card_cache.addLayout(cache_top)

        cache_btns = QHBoxLayout()
        self.btn_clear_cache = QPushButton(self.i18n.t("btn_clear_cache"))
        self.btn_clear_cache.setObjectName("CancelDangerBtn")
        self.btn_clear_cache.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_clear_cache.clicked.connect(self._on_clear_cache)
        cache_btns.addWidget(self.btn_clear_cache)

        self.btn_open_logs = QPushButton(self.i18n.t("btn_open_logs"))
        self.btn_open_logs.setObjectName("SecondaryBtn")
        self.btn_open_logs.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open_logs.clicked.connect(self._on_open_logs)
        cache_btns.addWidget(self.btn_open_logs)
        cache_btns.addStretch(1)
        card_cache.addLayout(cache_btns)

        self.lbl_cache_action_status = QLabel("")
        self.lbl_cache_action_status.setStyleSheet("color: #34D399; font-size: 11.5px;")
        self.lbl_cache_action_status.setWordWrap(True)
        card_cache.addWidget(self.lbl_cache_action_status)
        self._refresh_cache_stats()

        lay.addStretch(1)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

        # Footer Save / Cancel
        footer = QHBoxLayout()
        footer.addStretch(1)
        btn_cancel = QPushButton(self.i18n.t("btn_cancel"))
        btn_cancel.setObjectName("SecondaryBtn")
        btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_cancel.clicked.connect(self.reject)
        footer.addWidget(btn_cancel)

        btn_save = QPushButton(self.i18n.t("btn_save"))
        btn_save.setObjectName("PrimaryStartBtn")
        btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_save.clicked.connect(self._on_save)
        footer.addWidget(btn_save)
        outer.addLayout(footer)

    @staticmethod
    def _make_card(title: str, parent_layout: QVBoxLayout) -> QVBoxLayout:
        card = QFrame()
        card.setObjectName("ParamCard")
        card_lay = QVBoxLayout(card)
        card_lay.setContentsMargins(18, 15, 18, 15)
        card_lay.setSpacing(10)

        hdr = QLabel(title)
        hdr.setObjectName("SectionEyebrow")
        card_lay.addWidget(hdr)

        parent_layout.addWidget(card)
        return card_lay

    @staticmethod
    def _make_dspin(lo: float, hi: float, step: float, val: float) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(2)
        sp.setSingleStep(step)
        sp.setValue(val)
        return sp

    @staticmethod
    def _select_combo_data(combo: QComboBox, value: str) -> None:
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _toggle_advanced(self) -> None:
        now_open = not self.adv_container.isVisible()
        self.adv_container.setVisible(now_open)
        self.btn_toggle_adv.setText(
            self.i18n.t("btn_advanced_open" if now_open else "btn_advanced_closed")
        )

    def _on_profile_changed(self) -> None:
        if not self.chk_custom_cut.isChecked():
            prof_key = str(self.combo_profile.currentData() or "relaxed")
            self._sync_spins_from_profile(prof_key)

    def _sync_spins_from_profile(self, prof_key: str) -> None:
        prof = CUT_PROFILES.get(prof_key, CUT_PROFILES["relaxed"])
        self.sp_pad_start.setValue(prof.pad_start)
        self.sp_pad_end.setValue(prof.pad_end)
        self.sp_max_silence.setValue(prof.max_silence)
        self.sp_merge_gap.setValue(prof.merge_gap)
        self.sp_action_pre.setValue(prof.action_pre)
        self.sp_action_post.setValue(prof.action_post)
        self.sp_control_max.setValue(prof.control_max_duration)

    def _update_adv_spin_enabled(self) -> None:
        enabled = self.chk_custom_cut.isChecked()
        for sp in (
            self.sp_pad_start,
            self.sp_pad_end,
            self.sp_max_silence,
            self.sp_merge_gap,
            self.sp_action_pre,
            self.sp_action_post,
            self.sp_control_max,
        ):
            sp.setEnabled(enabled)
        if not enabled:
            self._sync_spins_from_profile(str(self.combo_profile.currentData() or "relaxed"))

    def _open_shorts_wizard(self) -> None:
        typed_url = self.edit_ollama_url.text().strip().rstrip("/")
        if typed_url:
            self.settings.ollama_url = typed_url
        wiz = ShortsWizardDialog(self.settings, self.i18n, parent=self)
        if wiz.exec() == QDialog.DialogCode.Accepted:
            self._select_combo_data(self.combo_ai_engine, self.settings.shorts_engine)
            self.combo_ollama_model.setCurrentText(self.settings.ollama_model)
            self.edit_gemini_key.setText(self.settings.gemini_api_key)
            self.combo_gemini_model.setCurrentText(self.settings.gemini_model)

    def _on_fetch_gemini_models(self) -> None:
        if self._fetch_thread is not None and self._fetch_thread.isRunning():
            return
        api_key = self.edit_gemini_key.text().strip() or self.settings.resolved_gemini_key()
        if not api_key:
            self.lbl_gemini_fetch_status.setStyleSheet("color: #FBBF24; font-size: 11.5px;")
            self.lbl_gemini_fetch_status.setText(self.i18n.t("gemini_fetch_no_key"))
            return
        self.btn_fetch_gemini_models.setEnabled(False)
        self.lbl_gemini_fetch_status.setStyleSheet("color: #38BDF8; font-size: 11.5px;")
        self.lbl_gemini_fetch_status.setText(self.i18n.t("gemini_fetching_models"))
        self._fetch_thread = GeminiModelsFetchThread(api_key)
        self._fetch_thread.fetched.connect(self._on_gemini_models_fetched)
        self._fetch_thread.start()

    def _on_gemini_models_fetched(self, models: list, err: str) -> None:
        self.btn_fetch_gemini_models.setEnabled(True)
        if err or not models:
            short_err = (err or "Empty list")[:120]
            self.lbl_gemini_fetch_status.setStyleSheet("color: #FBBF24; font-size: 11.5px;")
            self.lbl_gemini_fetch_status.setText(
                self.i18n.t("gemini_fetch_err", err=short_err)
            )
            return

        current_txt = self.combo_gemini_model.currentText().strip()
        merged: list[str] = []
        for m in (*models, *DEFAULT_GEMINI_UI_MODELS):
            if m and m not in merged:
                merged.append(m)
        self.combo_gemini_model.blockSignals(True)
        self.combo_gemini_model.clear()
        for m in merged:
            self.combo_gemini_model.addItem(m, m)
        if current_txt:
            self.combo_gemini_model.setCurrentText(current_txt)
        self.combo_gemini_model.blockSignals(False)

        self.lbl_gemini_fetch_status.setStyleSheet("color: #34D399; font-size: 11.5px;")
        self.lbl_gemini_fetch_status.setText(
            self.i18n.t("gemini_fetch_ok", count=len(models))
        )

    def _refresh_cache_stats(self) -> None:
        count, total_bytes = get_analysis_cache_stats(CACHE_DIR)
        if count <= 0:
            self.lbl_cache_stats.setText(self.i18n.t("cache_empty_text"))
        else:
            mb = total_bytes / (1024.0 * 1024.0)
            self.lbl_cache_stats.setText(
                self.i18n.t("cache_stats_fmt", count=count, mb=f"{mb:.2f}")
            )

    def _on_clear_cache(self) -> None:
        deleted_count, deleted_bytes = clear_analysis_cache(CACHE_DIR)
        mb = deleted_bytes / (1024.0 * 1024.0)
        self._refresh_cache_stats()
        self.lbl_cache_action_status.setText(
            self.i18n.t("cache_cleared_fmt", count=deleted_count, mb=f"{mb:.2f}")
        )

    def _on_open_logs(self) -> None:
        log_dir = DIAG_LOG_PATH.parent
        log_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(log_dir))
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(log_dir)))

    def _on_browse_output(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            self.i18n.t("dialog_select_output"),
            self.edit_output_dir.text(),
        )
        if chosen:
            self.edit_output_dir.setText(chosen)

    def _on_save(self) -> None:
        new_ui_lang = str(self.combo_ui_lang.currentData() or "tr")
        self.language_changed = new_ui_lang != self.settings.ui_lang

        self.settings.ui_lang = new_ui_lang
        self.settings.speech_lang = str(self.combo_speech_lang.currentData() or "auto")
        self.settings.whisper_model = (
            self.combo_whisper_model.currentData()
            or self.combo_whisper_model.currentText().strip()
            or "large-v3"
        )
        self.settings.hardware = str(self.combo_hardware.currentData() or "auto")
        self.settings.output_dir = self.edit_output_dir.text().strip()

        self.settings.editor_format = normalize_editor_format(
            self.combo_editor.currentData()
        )
        self.settings.cut_profile = str(self.combo_profile.currentData() or "relaxed")
        self.settings.use_custom_cut = self.chk_custom_cut.isChecked()
        self.settings.custom_pad_start = round(self.sp_pad_start.value(), 2)
        self.settings.custom_pad_end = round(self.sp_pad_end.value(), 2)
        self.settings.custom_max_silence = round(self.sp_max_silence.value(), 2)
        self.settings.custom_merge_gap = round(self.sp_merge_gap.value(), 2)
        self.settings.custom_action_pre = round(self.sp_action_pre.value(), 2)
        self.settings.custom_action_post = round(self.sp_action_post.value(), 2)
        self.settings.custom_control_max = round(self.sp_control_max.value(), 1)

        self.settings.shorts_style = str(self.combo_shorts_style.currentData() or "story")
        self.settings.montage_game_profile = normalize_montage_game_profile(
            self.combo_montage_game_profile.currentData()
        )
        self.settings.framing_mode = str(self.combo_framing_mode.currentData() or "center")
        self.settings.shorts_output_mode = str(
            self.combo_shorts_output.currentData() or "mp4_davinci"
        )
        self.settings.shorts_video_encoder = normalize_shorts_video_encoder(
            self.combo_shorts_encoder.currentData()
        )
        self.settings.initial_prompt = self.edit_initial_prompt.text().strip()
        self.settings.subtitle_margin_v = int(self.sp_margin_v.value())

        new_engine = str(self.combo_ai_engine.currentData() or "fast")
        self.settings.shorts_engine = new_engine
        if new_engine in ("ollama", "gemini"):
            self.settings.shorts_wizard_completed = True
        self.settings.ollama_url = (
            self.edit_ollama_url.text().strip().rstrip("/") or "http://127.0.0.1:11434"
        )
        self.settings.ollama_model = self.combo_ollama_model.currentText().strip() or "qwen2.5:7b"
        self.settings.gemini_api_key = self.edit_gemini_key.text().strip()
        self.settings.gemini_model = (
            self.combo_gemini_model.currentText().strip() or DEFAULT_GEMINI_UI_MODELS[0]
        )

        self.settings.save()
        if self.language_changed:
            self.i18n.set_language(new_ui_lang)
        self.accept()

    def done(self, result: int) -> None:
        if self._fetch_thread is not None and self._fetch_thread.isRunning():
            self._fetch_thread.wait(1500)
        super().done(result)
