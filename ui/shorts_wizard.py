"""Smart GPU/VRAM Shorts Engine Setup Pop-up Wizard.
Automatically opens on first entry into Shorts mode (or anytime from Settings).
Inspects nvidia-smi in a background QThread, recommends the ideal model tier for 4/6/8/12+ GB VRAM
or Fast Mode / Gemini API when no dedicated NVIDIA GPU is present, and supports one-click 'ollama pull'.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QVBoxLayout,
)

from core.gemini_models import DEFAULT_GEMINI_MODEL, GEMINI_MODEL_CHOICES
from core.shorts_ai import (
    DEFAULT_OLLAMA_MODEL,
    MIN_OLLAMA_VERSION,
    check_ollama_status,
    detect_gpu_and_recommend,
    pull_ollama_model,
)
from ui import APP_ICON_PATH, I18n, UserSettings


class HardwareProbeThread(QThread):
    probed = Signal(dict, dict)

    def __init__(self, ollama_url: str = "") -> None:
        super().__init__()
        self.ollama_url = ollama_url

    def run(self) -> None:
        gpu_info = detect_gpu_and_recommend()
        ollama_info = check_ollama_status(base_url=self.ollama_url)
        self.probed.emit(gpu_info, ollama_info)


class OllamaPullThread(QThread):
    progress_line = Signal(str)
    finished_pull = Signal(bool, str)

    def __init__(self, model_name: str) -> None:
        super().__init__()
        self.model_name = model_name

    def run(self) -> None:
        try:
            pull_ollama_model(
                self.model_name,
                progress_callback=lambda line: self.progress_line.emit(line),
            )
            self.finished_pull.emit(True, "")
        except Exception as exc:
            self.finished_pull.emit(False, str(exc))


class ShortsWizardDialog(QDialog):
    """Smart hardware-aware setup wizard for choosing among Ollama, Fast No-AI, and Gemini API."""

    def __init__(self, settings: UserSettings, i18n: I18n, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.i18n = i18n
        self._gpu_info: dict[str, Any] = {}
        self._ollama_info: dict[str, Any] = {"installed": False, "models": []}
        self._probe_completed: bool = False
        self._probe_thread: HardwareProbeThread | None = None
        self._pull_thread: OllamaPullThread | None = None

        self.setWindowTitle(self.i18n.t("wizard_title"))
        if APP_ICON_PATH.is_file():
            self.setWindowIcon(QIcon(str(APP_ICON_PATH)))
        self.setMinimumWidth(640)
        self.setModal(True)

        self._build_ui()
        self._start_hardware_probe()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 22)
        root.setSpacing(14)

        # Header
        title_lbl = QLabel(self.i18n.t("wizard_title"))
        title_lbl.setStyleSheet("font-size: 18px; font-weight: 700; color: #F8FAFC;")
        title_lbl.setWordWrap(True)
        root.addWidget(title_lbl)

        sub_lbl = QLabel(self.i18n.t("wizard_subtitle"))
        sub_lbl.setStyleSheet("color: #94A3B8; font-size: 13px;")
        sub_lbl.setWordWrap(True)
        root.addWidget(sub_lbl)

        # Top GPU / VRAM Banner
        self.gpu_banner = QFrame()
        self.gpu_banner.setStyleSheet(
            "QFrame { background-color: rgba(14, 165, 233, 0.12); "
            "border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 11px; }"
        )
        banner_lay = QHBoxLayout(self.gpu_banner)
        banner_lay.setContentsMargins(14, 10, 14, 10)
        self.gpu_label = QLabel("...")
        self.gpu_label.setStyleSheet("color: #7DD3FC; font-weight: 600; border: none;")
        self.gpu_label.setWordWrap(True)
        banner_lay.addWidget(self.gpu_label)
        root.addWidget(self.gpu_banner)

        self.radio_group = QButtonGroup(self)

        # ---------------- Option 1: Local AI (Ollama) ----------------
        self.card_ollama = QFrame()
        self.card_ollama.setObjectName("GlassCard")
        ol_lay = QVBoxLayout(self.card_ollama)
        ol_lay.setContentsMargins(16, 14, 16, 14)
        ol_lay.setSpacing(8)

        ol_top = QHBoxLayout()
        self.rb_ollama = QRadioButton(self.i18n.t("opt_ollama_title"))
        self.rb_ollama.setStyleSheet("font-weight: 700; font-size: 14px; color: #F1F5F9;")
        self.radio_group.addButton(self.rb_ollama)
        ol_top.addWidget(self.rb_ollama, 1)

        self.badge_ollama = self._make_recommended_badge()
        self.badge_ollama.setVisible(False)
        ol_top.addWidget(self.badge_ollama)
        ol_lay.addLayout(ol_top)

        ol_desc = QLabel(self.i18n.t("opt_ollama_desc"))
        ol_desc.setStyleSheet("color: #94A3B8; font-size: 12px;")
        ol_desc.setWordWrap(True)
        ol_lay.addWidget(ol_desc)

        model_row = QHBoxLayout()
        model_lbl = QLabel(self.i18n.t("lbl_ollama_model"))
        model_lbl.setStyleSheet("color: #CBD5E1;")
        model_row.addWidget(model_lbl)

        self.combo_ollama_model = QComboBox()
        self.combo_ollama_model.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._model_items = [
            ("qwen2.5:3b", self.i18n.t("model_tier_4gb_safe")),
            ("qwen3:4b-instruct", self.i18n.t("model_tier_4gb_qual")),
            ("qwen3.5:4b", self.i18n.t("model_tier_6gb_rec")),
            ("qwen3:8b", self.i18n.t("model_tier_8gb_rec")),
            ("qwen3.5:9b", self.i18n.t("model_tier_12gb_rec")),
            ("qwen3:14b", self.i18n.t("model_tier_12gb_text")),
            ("gemma4:12b", self.i18n.t("model_tier_12gb_alt")),
        ]
        for code, label in self._model_items:
            self.combo_ollama_model.addItem(label, code)
        model_row.addWidget(self.combo_ollama_model, 1)
        ol_lay.addLayout(model_row)

        action_row = QHBoxLayout()
        self.ollama_status_lbl = QLabel("")
        self.ollama_status_lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")
        self.ollama_status_lbl.setWordWrap(True)
        action_row.addWidget(self.ollama_status_lbl, 1)

        self.btn_ollama_link = QPushButton(self.i18n.t("ollama_download_link"))
        self.btn_ollama_link.setObjectName("AccentBtn")
        self.btn_ollama_link.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ollama_link.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl("https://ollama.com"))
        )
        self.btn_ollama_link.setVisible(False)
        action_row.addWidget(self.btn_ollama_link)

        self.btn_pull_model = QPushButton(self.i18n.t("btn_pull_model"))
        self.btn_pull_model.setObjectName("AccentBtn")
        self.btn_pull_model.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_pull_model.clicked.connect(self._on_pull_model_clicked)
        self.btn_pull_model.setVisible(False)
        action_row.addWidget(self.btn_pull_model)

        self.btn_refresh_ollama = QPushButton(self.i18n.t("btn_refresh_ollama"))
        self.btn_refresh_ollama.setObjectName("SecondaryBtn")
        self.btn_refresh_ollama.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh_ollama.clicked.connect(self._start_hardware_probe)
        action_row.addWidget(self.btn_refresh_ollama)

        ol_lay.addLayout(action_row)

        self.ollama_version_warn_lbl = QLabel("")
        self.ollama_version_warn_lbl.setStyleSheet("color: #FBBF24; font-size: 11.5px;")
        self.ollama_version_warn_lbl.setWordWrap(True)
        self.ollama_version_warn_lbl.setVisible(False)
        ol_lay.addWidget(self.ollama_version_warn_lbl)

        root.addWidget(self.card_ollama)

        # ---------------- Option 2: Fast Mode (No AI) ----------------
        self.card_fast = QFrame()
        self.card_fast.setObjectName("GlassCard")
        fa_lay = QVBoxLayout(self.card_fast)
        fa_lay.setContentsMargins(16, 14, 16, 14)
        fa_lay.setSpacing(6)

        fa_top = QHBoxLayout()
        self.rb_fast = QRadioButton(self.i18n.t("opt_fast_title"))
        self.rb_fast.setStyleSheet("font-weight: 700; font-size: 14px; color: #F1F5F9;")
        self.radio_group.addButton(self.rb_fast)
        fa_top.addWidget(self.rb_fast, 1)

        self.badge_fast = self._make_recommended_badge()
        self.badge_fast.setVisible(False)
        fa_top.addWidget(self.badge_fast)
        fa_lay.addLayout(fa_top)

        fa_desc = QLabel(self.i18n.t("opt_fast_desc"))
        fa_desc.setStyleSheet("color: #94A3B8; font-size: 12px;")
        fa_desc.setWordWrap(True)
        fa_lay.addWidget(fa_desc)
        root.addWidget(self.card_fast)

        # ---------------- Option 3: Google Gemini API ----------------
        self.card_gemini = QFrame()
        self.card_gemini.setObjectName("GlassCard")
        ge_lay = QVBoxLayout(self.card_gemini)
        ge_lay.setContentsMargins(16, 14, 16, 14)
        ge_lay.setSpacing(8)

        ge_top = QHBoxLayout()
        self.rb_gemini = QRadioButton(self.i18n.t("opt_gemini_title"))
        self.rb_gemini.setStyleSheet("font-weight: 700; font-size: 14px; color: #F1F5F9;")
        self.radio_group.addButton(self.rb_gemini)
        ge_top.addWidget(self.rb_gemini, 1)

        self.badge_gemini = self._make_recommended_badge()
        self.badge_gemini.setVisible(False)
        ge_top.addWidget(self.badge_gemini)
        ge_lay.addLayout(ge_top)

        ge_desc = QLabel(self.i18n.t("opt_gemini_desc"))
        ge_desc.setStyleSheet("color: #94A3B8; font-size: 12px;")
        ge_desc.setWordWrap(True)
        ge_lay.addWidget(ge_desc)

        quota_lbl = QLabel(self.i18n.t("gemini_quota_warning"))
        quota_lbl.setStyleSheet("color: #FBBF24; font-size: 12px;")
        quota_lbl.setWordWrap(True)
        ge_lay.addWidget(quota_lbl)

        ge_model_row = QHBoxLayout()
        ge_model_lbl = QLabel(self.i18n.t("lbl_gemini_model"))
        ge_model_lbl.setStyleSheet("color: #CBD5E1;")
        ge_model_row.addWidget(ge_model_lbl)

        self.combo_gemini_model = QComboBox()
        self.combo_gemini_model.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        for m_id in GEMINI_MODEL_CHOICES:
            self.combo_gemini_model.addItem(m_id, m_id)
        cur_gm = (self.settings.gemini_model or DEFAULT_GEMINI_MODEL).strip()
        gm_idx = self.combo_gemini_model.findData(cur_gm)
        if gm_idx < 0 and cur_gm:
            self.combo_gemini_model.addItem(cur_gm, cur_gm)
            gm_idx = self.combo_gemini_model.findData(cur_gm)
        if gm_idx >= 0:
            self.combo_gemini_model.setCurrentIndex(gm_idx)
        ge_model_row.addWidget(self.combo_gemini_model, 1)
        ge_lay.addLayout(ge_model_row)

        key_row = QHBoxLayout()
        key_lbl = QLabel(self.i18n.t("lbl_gemini_key"))
        key_lbl.setStyleSheet("color: #CBD5E1;")
        key_row.addWidget(key_lbl)

        self.edit_gemini_key = QLineEdit(self.settings.gemini_api_key)
        self.edit_gemini_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_gemini_key.setPlaceholderText(self.i18n.t("placeholder_gemini_key"))
        key_row.addWidget(self.edit_gemini_key, 1)

        btn_studio = QPushButton(self.i18n.t("gemini_studio_link"))
        btn_studio.setObjectName("SecondaryBtn")
        btn_studio.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_studio.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl("https://aistudio.google.com/apikey"))
        )
        key_row.addWidget(btn_studio)
        ge_lay.addLayout(key_row)

        root.addWidget(self.card_gemini)

        # Restore existing selection if already configured
        cur_saved_model = (self.settings.ollama_model or DEFAULT_OLLAMA_MODEL).strip()
        idx = self.combo_ollama_model.findData(cur_saved_model)
        if idx < 0 and cur_saved_model:
            self.combo_ollama_model.addItem(cur_saved_model, cur_saved_model)
            idx = self.combo_ollama_model.findData(cur_saved_model)
        if idx >= 0:
            self.combo_ollama_model.setCurrentIndex(idx)
        self.combo_ollama_model.currentIndexChanged.connect(self._refresh_ollama_controls)

        if self.settings.shorts_engine == "ollama":
            self.rb_ollama.setChecked(True)
        elif self.settings.shorts_engine == "gemini":
            self.rb_gemini.setChecked(True)
        else:
            self.rb_fast.setChecked(True)

        self.radio_group.buttonToggled.connect(self._update_card_borders)
        self._update_card_borders()

        # Bottom Buttons
        bottom_row = QHBoxLayout()
        bottom_row.addStretch(1)

        btn_cancel = QPushButton(self.i18n.t("btn_cancel"))
        btn_cancel.setObjectName("SecondaryBtn")
        btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_cancel.clicked.connect(self.reject)
        bottom_row.addWidget(btn_cancel)

        self.btn_apply = QPushButton(self.i18n.t("btn_wizard_apply"))
        self.btn_apply.setObjectName("PrimaryStartBtn")
        self.btn_apply.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_apply.clicked.connect(self._on_apply)
        bottom_row.addWidget(self.btn_apply)

        root.addLayout(bottom_row)

    def _make_recommended_badge(self) -> QLabel:
        badge = QLabel(self.i18n.t("badge_recommended"))
        badge.setStyleSheet(
            "background-color: rgba(16, 185, 129, 0.18); color: #34D399; "
            "border: 1px solid rgba(52, 211, 153, 0.45); border-radius: 8px; "
            "padding: 2px 10px; font-size: 11px; font-weight: 700;"
        )
        return badge

    def _update_card_borders(self) -> None:
        pairs = [
            (self.card_ollama, self.rb_ollama.isChecked()),
            (self.card_fast, self.rb_fast.isChecked()),
            (self.card_gemini, self.rb_gemini.isChecked()),
        ]
        for card, active in pairs:
            card.setObjectName("GlassCardActive" if active else "GlassCard")
            card.style().unpolish(card)
            card.style().polish(card)

    def _start_hardware_probe(self) -> None:
        if self._probe_thread is not None and self._probe_thread.isRunning():
            return
        self._probe_completed = False
        self.btn_ollama_link.setVisible(False)
        self.btn_pull_model.setVisible(False)
        self.ollama_version_warn_lbl.setVisible(False)
        self.btn_refresh_ollama.setEnabled(False)
        self.ollama_status_lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")
        self.ollama_status_lbl.setText(self.i18n.t("ollama_checking"))
        self._probe_thread = HardwareProbeThread(self.settings.ollama_url)
        self._probe_thread.probed.connect(self._on_hardware_probed)
        self._probe_thread.start()

    def _on_hardware_probed(self, gpu_info: dict[str, Any], ollama_info: dict[str, Any]) -> None:
        self._probe_completed = True
        self.btn_refresh_ollama.setEnabled(True)
        self._gpu_info = gpu_info
        self._ollama_info = ollama_info

        prev_selected = str(self.combo_ollama_model.currentData() or self.settings.ollama_model or DEFAULT_OLLAMA_MODEL)
        curated_codes = {code for code, _ in self._model_items}
        local_models = [str(m).strip() for m in (ollama_info.get("models") or []) if str(m).strip()]
        primary = str(gpu_info.get("primary_model") or DEFAULT_OLLAMA_MODEL)
        has_nvidia = bool(gpu_info.get("has_nvidia"))
        rec_tag = f" ★ {self.i18n.t('badge_recommended')}"
        installed_tag = self.i18n.t("ollama_installed_tag")

        self.combo_ollama_model.blockSignals(True)
        self.combo_ollama_model.clear()
        for code, base_label in self._model_items:
            txt = base_label + (rec_tag if (has_nvidia and code == primary) else "")
            self.combo_ollama_model.addItem(txt, code)
        for lm in local_models:
            if lm not in curated_codes:
                self.combo_ollama_model.addItem(f"{lm} ({installed_tag})", lm)
        if prev_selected and self.combo_ollama_model.findData(prev_selected) < 0:
            self.combo_ollama_model.addItem(prev_selected, prev_selected)
        self.combo_ollama_model.blockSignals(False)

        if has_nvidia:
            self.gpu_label.setText(
                self.i18n.t(
                    "gpu_detected_fmt",
                    gpu=gpu_info.get("gpu_name", "NVIDIA GPU"),
                    vram=gpu_info.get("vram_gb", 0),
                )
            )
            self.badge_ollama.setVisible(True)
            self.badge_fast.setVisible(False)
            self.badge_gemini.setVisible(False)

            target_model = primary if not self.settings.shorts_wizard_completed else prev_selected
            idx = self.combo_ollama_model.findData(target_model)
            if idx >= 0:
                self.combo_ollama_model.setCurrentIndex(idx)
            if not self.settings.shorts_wizard_completed and ollama_info.get("installed"):
                self.rb_ollama.setChecked(True)
        else:
            self.gpu_label.setText(self.i18n.t("gpu_not_detected"))
            self.badge_ollama.setVisible(False)
            self.badge_fast.setVisible(True)
            self.badge_gemini.setVisible(True)
            idx = self.combo_ollama_model.findData(prev_selected)
            if idx >= 0:
                self.combo_ollama_model.setCurrentIndex(idx)
            if not self.settings.shorts_wizard_completed:
                self.rb_fast.setChecked(True)

        if ollama_info.get("version_outdated"):
            self.ollama_version_warn_lbl.setText(
                self.i18n.t(
                    "ollama_version_warning",
                    version=ollama_info.get("version", ""),
                    min_version=MIN_OLLAMA_VERSION,
                )
            )
            self.ollama_version_warn_lbl.setVisible(True)
        else:
            self.ollama_version_warn_lbl.setVisible(False)

        self._refresh_ollama_controls()
        self._update_card_borders()

    def _refresh_ollama_controls(self) -> None:
        if not self._probe_completed:
            self.ollama_status_lbl.setText(self.i18n.t("ollama_checking"))
            self.ollama_status_lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")
            self.btn_ollama_link.setVisible(False)
            self.btn_pull_model.setVisible(False)
            return

        selected_model = str(self.combo_ollama_model.currentData() or DEFAULT_OLLAMA_MODEL)
        installed = bool(self._ollama_info.get("installed"))
        local_models = [str(m) for m in self._ollama_info.get("models", [])]

        if not installed:
            self.ollama_status_lbl.setText(self.i18n.t("ollama_not_installed"))
            self.ollama_status_lbl.setStyleSheet("color: #FBBF24; font-size: 12px;")
            self.btn_ollama_link.setVisible(True)
            self.btn_pull_model.setVisible(False)
            return

        self.btn_ollama_link.setVisible(False)
        model_present = any(
            m == selected_model or m.startswith(selected_model + "-") for m in local_models
        )
        if model_present:
            self.ollama_status_lbl.setText(
                self.i18n.t("ollama_installed_ready", model=selected_model)
            )
            self.ollama_status_lbl.setStyleSheet("color: #34D399; font-size: 12px; font-weight: 600;")
            self.btn_pull_model.setVisible(False)
        else:
            self.ollama_status_lbl.setText(self.i18n.t("ollama_model_missing"))
            self.ollama_status_lbl.setStyleSheet("color: #94A3B8; font-size: 12px;")
            self.btn_pull_model.setVisible(True)

    def _on_pull_model_clicked(self) -> None:
        if self._pull_thread is not None and self._pull_thread.isRunning():
            return
        model_name = str(self.combo_ollama_model.currentData() or DEFAULT_OLLAMA_MODEL)
        self.btn_pull_model.setEnabled(False)
        self.btn_apply.setEnabled(False)
        self.ollama_status_lbl.setStyleSheet("color: #38BDF8; font-size: 12px;")
        self.ollama_status_lbl.setText(self.i18n.t("pulling_model_status", line=model_name))

        self._pull_thread = OllamaPullThread(model_name)
        self._pull_thread.progress_line.connect(
            lambda line: self.ollama_status_lbl.setText(
                self.i18n.t("pulling_model_status", line=line[:70])
            )
        )
        self._pull_thread.finished_pull.connect(self._on_pull_finished)
        self._pull_thread.start()

    def _on_pull_finished(self, ok: bool, err: str) -> None:
        self.btn_pull_model.setEnabled(True)
        self.btn_apply.setEnabled(True)
        if ok:
            self.ollama_status_lbl.setStyleSheet("color: #34D399; font-size: 12px; font-weight: 600;")
            self.ollama_status_lbl.setText(self.i18n.t("pull_success"))
            self._start_hardware_probe()
        else:
            self.ollama_status_lbl.setStyleSheet("color: #F87171; font-size: 12px;")
            self.ollama_status_lbl.setText(err[:120])

    def _on_apply(self) -> None:
        if self.rb_ollama.isChecked():
            self.settings.shorts_engine = "ollama"
        elif self.rb_gemini.isChecked():
            self.settings.shorts_engine = "gemini"
        else:
            self.settings.shorts_engine = "fast"

        self.settings.ollama_model = str(self.combo_ollama_model.currentData() or DEFAULT_OLLAMA_MODEL)
        self.settings.gemini_model = str(
            self.combo_gemini_model.currentData() or DEFAULT_GEMINI_MODEL
        )
        self.settings.gemini_api_key = self.edit_gemini_key.text().strip()
        self.settings.shorts_wizard_completed = True
        self.settings.save()
        self.accept()

    def done(self, result: int) -> None:
        if self._probe_thread is not None and self._probe_thread.isRunning():
            self._probe_thread.wait(1500)
        super().done(result)

