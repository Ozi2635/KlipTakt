"""Compact 3-Card Settings Dialog:
1) General: UI Language, Spoken Language, Hardware (Auto CUDA/CPU), Output Folder
2) Rough Cut: Editing Software (.fcpxml / .xml / Both), Cut Profile (Tight / Balanced / Relaxed) + collapsible 'Advanced Settings ▸'
3) Shorts: Open Engine Wizard button, Custom Terms (initial_prompt), Subtitle Height (MarginV)
"""

from __future__ import annotations

from PySide6.QtCore import Qt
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

from core.rough_cut import CUT_PROFILES
from ui import I18n, UserSettings
from ui.shorts_wizard import ShortsWizardDialog


class SettingsDialog(QDialog):
    """Minimal 3-card dark-glass settings window with ~30% horizontal room for DE/RU strings."""

    def __init__(self, settings: UserSettings, i18n: I18n, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.i18n = i18n
        self.language_changed = False

        self.setWindowTitle(self.i18n.t("settings_window_title"))
        self.setMinimumWidth(620)
        self.setMinimumHeight(560)
        self.setModal(True)

        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 18)
        outer.setSpacing(14)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(4, 4, 8, 4)
        lay.setSpacing(14)

        # ==================== CARD 1: GENERAL ====================
        card_gen = self._make_card(self.i18n.t("card_general_title"), lay)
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
        form_gen.addRow(self.i18n.t("lbl_speech_lang"), self.combo_speech_lang)

        self.combo_hardware = QComboBox()
        self.combo_hardware.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for code, key in (
            ("auto", "hw_auto"),
            ("cuda", "hw_cuda"),
            ("cpu", "hw_cpu"),
        ):
            self.combo_hardware.addItem(self.i18n.t(key), code)
        self._select_combo_data(self.combo_hardware, self.settings.hardware)
        form_gen.addRow(self.i18n.t("lbl_hardware"), self.combo_hardware)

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

        card_gen.addLayout(form_gen)

        # ==================== CARD 2: ROUGH CUT ====================
        card_rough = self._make_card(self.i18n.t("card_rough_title"), lay)
        form_rough = QFormLayout()
        form_rough.setHorizontalSpacing(18)
        form_rough.setVerticalSpacing(10)

        self.combo_editor = QComboBox()
        self.combo_editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for code, key in (
            ("davinci", "editor_davinci"),
            ("premiere", "editor_premiere"),
            ("both", "editor_both"),
        ):
            self.combo_editor.addItem(self.i18n.t(key), code)
        self._select_combo_data(self.combo_editor, self.settings.editor_format)
        form_rough.addRow(self.i18n.t("lbl_editor"), self.combo_editor)

        self.combo_profile = QComboBox()
        self.combo_profile.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for code, key in (
            ("tight", "profile_tight"),
            ("balanced", "profile_balanced"),
            ("relaxed", "profile_relaxed"),
        ):
            self.combo_profile.addItem(self.i18n.t(key), code)
        self._select_combo_data(self.combo_profile, self.settings.cut_profile)
        self.combo_profile.currentIndexChanged.connect(self._on_profile_changed)
        form_rough.addRow(self.i18n.t("lbl_cut_profile"), self.combo_profile)
        card_rough.addLayout(form_rough)

        # Collapsible "Advanced Settings ▸"
        self.btn_toggle_adv = QPushButton(self.i18n.t("btn_advanced_closed"))
        self.btn_toggle_adv.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_adv.setStyleSheet(
            "QPushButton { background: transparent; color: #38BDF8; border: none; "
            "text-align: left; font-weight: 600; padding: 4px 0px; }"
            "QPushButton:hover { color: #7DD3FC; }"
        )
        self.btn_toggle_adv.clicked.connect(self._toggle_advanced)
        card_rough.addWidget(self.btn_toggle_adv)

        self.adv_container = QWidget()
        self.adv_container.setVisible(False)
        adv_lay = QVBoxLayout(self.adv_container)
        adv_lay.setContentsMargins(6, 4, 4, 4)
        adv_lay.setSpacing(8)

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

        fields = [
            ("adv_pad_start", self.sp_pad_start),
            ("adv_pad_end", self.sp_pad_end),
            ("adv_max_silence", self.sp_max_silence),
            ("adv_merge_gap", self.sp_merge_gap),
            ("adv_action_pre", self.sp_action_pre),
            ("adv_action_post", self.sp_action_post),
            ("adv_control_max", self.sp_control_max),
        ]
        for idx, (lbl_key, spin) in enumerate(fields):
            row = idx // 2
            col = (idx % 2) * 2
            lbl = QLabel(self.i18n.t(lbl_key))
            lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")
            grid.addWidget(lbl, row, col)
            grid.addWidget(spin, row, col + 1)

        adv_lay.addLayout(grid)
        card_rough.addWidget(self.adv_container)
        if not self.settings.use_custom_cut:
            self._sync_spins_from_profile(str(self.combo_profile.currentData() or "relaxed"))
        self._update_adv_spin_enabled()

        # ==================== CARD 3: SHORTS ====================
        card_shorts = self._make_card(self.i18n.t("card_shorts_title"), lay)
        form_shorts = QFormLayout()
        form_shorts.setHorizontalSpacing(18)
        form_shorts.setVerticalSpacing(10)

        self.combo_shorts_style = QComboBox()
        self.combo_shorts_style.addItem(self.i18n.t("shorts_style_story"), "story")
        self.combo_shorts_style.addItem(self.i18n.t("shorts_style_montage"), "montage")
        self._select_combo_data(self.combo_shorts_style, self.settings.shorts_style)
        form_shorts.addRow(self.i18n.t("lbl_shorts_style"), self.combo_shorts_style)

        self.combo_montage_game_profile = QComboBox()
        self.combo_montage_game_profile.addItem(
            self.i18n.t("game_profile_generic"), "generic"
        )
        self.combo_montage_game_profile.addItem(
            self.i18n.t("game_profile_war_thunder"), "war_thunder"
        )
        self._select_combo_data(
            self.combo_montage_game_profile, self.settings.montage_game_profile
        )
        form_shorts.addRow(
            self.i18n.t("lbl_montage_game_profile"), self.combo_montage_game_profile
        )

        self.combo_framing_mode = QComboBox()
        self.combo_framing_mode.addItem(
            self.i18n.t("shorts_framing_menu_center"), "center"
        )
        self.combo_framing_mode.addItem(
            self.i18n.t("shorts_framing_menu_podcast"), "podcast"
        )
        self.combo_framing_mode.addItem(
            self.i18n.t("shorts_framing_menu_split_facecam"), "split_facecam"
        )
        self._select_combo_data(self.combo_framing_mode, self.settings.framing_mode)
        form_shorts.addRow(self.i18n.t("lbl_shorts_framing"), self.combo_framing_mode)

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
        form_shorts.addRow(self.i18n.t("lbl_shorts_output"), self.combo_shorts_output)

        wiz_row = QHBoxLayout()
        self.lbl_current_engine = QLabel(self._format_engine_label())
        self.lbl_current_engine.setStyleSheet("color: #7DD3FC; font-weight: 600;")
        wiz_row.addWidget(self.lbl_current_engine, 1)

        btn_wiz = QPushButton(self.i18n.t("btn_open_wizard"))
        btn_wiz.setObjectName("AccentBtn")
        btn_wiz.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_wiz.clicked.connect(self._open_shorts_wizard)
        wiz_row.addWidget(btn_wiz)
        form_shorts.addRow(self.i18n.t("lbl_shorts_engine"), wiz_row)

        self.edit_initial_prompt = QLineEdit(self.settings.initial_prompt)
        self.edit_initial_prompt.setPlaceholderText(self.i18n.t("placeholder_initial_prompt"))
        form_shorts.addRow(self.i18n.t("lbl_initial_prompt"), self.edit_initial_prompt)

        self.sp_margin_v = QSpinBox()
        self.sp_margin_v.setRange(100, 1300)
        self.sp_margin_v.setSingleStep(20)
        self.sp_margin_v.setValue(int(self.settings.subtitle_margin_v))
        form_shorts.addRow(self.i18n.t("lbl_margin_v"), self.sp_margin_v)

        card_shorts.addLayout(form_shorts)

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
        card.setObjectName("GlassCard")
        card_lay = QVBoxLayout(card)
        card_lay.setContentsMargins(18, 15, 18, 15)
        card_lay.setSpacing(10)

        hdr = QLabel(title)
        hdr.setStyleSheet("font-size: 14px; font-weight: 700; color: #38BDF8;")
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

    def _format_engine_label(self) -> str:
        eng = self.settings.shorts_engine
        if eng == "ollama":
            return self.i18n.t("engine_short_ollama", model=self.settings.ollama_model)
        if eng == "gemini":
            return self.i18n.t("engine_short_gemini")
        return self.i18n.t("engine_short_fast")

    def _open_shorts_wizard(self) -> None:
        wiz = ShortsWizardDialog(self.settings, self.i18n, parent=self)
        if wiz.exec() == QDialog.DialogCode.Accepted:
            self.lbl_current_engine.setText(self._format_engine_label())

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
        self.settings.hardware = str(self.combo_hardware.currentData() or "auto")
        self.settings.output_dir = self.edit_output_dir.text().strip()

        self.settings.editor_format = str(self.combo_editor.currentData() or "davinci")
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
        self.settings.montage_game_profile = str(
            self.combo_montage_game_profile.currentData() or "generic"
        )
        self.settings.framing_mode = str(self.combo_framing_mode.currentData() or "center")
        self.settings.shorts_output_mode = str(
            self.combo_shorts_output.currentData() or "mp4_davinci"
        )
        self.settings.initial_prompt = self.edit_initial_prompt.text().strip()
        self.settings.subtitle_margin_v = int(self.sp_margin_v.value())

        self.settings.save()
        if self.language_changed:
            self.i18n.set_language(new_ui_lang)
        self.accept()
