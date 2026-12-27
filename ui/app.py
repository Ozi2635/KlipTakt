"""KlipTakt — Minimal Dark-Glass HUD Desktop Application (PySide6).
Strictly 3 clean blocks:
1) Top Bar: 'KlipTakt' brand on left, neon-bordered 2-mode switch ('Rough Cut' | 'Shorts') in center, '⚙' on right
2) Center Area: Dashed drag-and-drop / file picker (never copies 20-40 GB videos, reads path in-place);
   shows compact file card (thumbnail, name, duration, ×) + clickable 1-line audio track summary in Rough Cut mode
3) Bottom Area: Purple-turquoise gradient '▶ START' button + 1-line mode info; smoothly morphs into
   non-blocking QThread live progress bar during processing, and summary + 'Open Output Folder' when done.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
import threading
import traceback
from typing import Any

# Ensure project root is on sys.path when launched via 'pythonw.exe ui\app.py'
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QDragEnterEvent, QDropEvent, QIcon, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsDropShadowEffect,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core import CACHE_DIR, SUPPORTED_VIDEO_EXTENSIONS
from core.cancellation import OperationCancelled, ProcessController
from core.gemini_models import GeminiAPIError
from core.logging_utils import DIAG_LOG_PATH, append_crash_log
from core.audio_analyzer import (
    detect_audio_tracks,
    extract_thumbnail,
    probe_media,
)
from core.pipeline import (
    AIEditConfig,
    RoughCutConfig,
    ShortsConfig,
    run_ai_edit_pipeline,
    run_rough_cut_pipeline,
    run_shorts_pipeline,
)
from core.transcriber import format_hh_mm_ss
from ui import (
    APP_ICON_PATH,
    APP_VERSION,
    DARK_GLASS_QSS,
    I18n,
    UserSettings,
    normalize_editor_format,
    normalize_montage_game_profile,
    normalize_shorts_video_encoder,
    resolve_ai_action_guard_state,
    resolve_ai_status_badge,
    resolve_shorts_middle_card_mode,
)
from ui.settings_dialog import SettingsDialog
from ui.shorts_wizard import ShortsWizardDialog


def _format_file_size(size_mb: float) -> str:
    if size_mb >= 1024.0:
        return f"{size_mb / 1024.0:.2f} GB"
    return f"{size_mb:.0f} MB"


class MediaInspectWorker(QThread):
    """Non-blocking background inspector when a video is dropped/selected (thumbnail + track scan)."""

    inspected = Signal(str, dict, dict, str)
    failed = Signal(str)

    def __init__(self, video_path: Path) -> None:
        super().__init__()
        self.video_path = video_path

    def run(self) -> None:
        try:
            probe = probe_media(self.video_path)
            dur = float(probe["video"]["sure_sn"])
            digest = hashlib.sha256(str(self.video_path.resolve()).encode("utf-8")).hexdigest()[:12]
            thumb_target = CACHE_DIR / "thumbs" / f"thumb_{digest}.jpg"
            thumb_res = extract_thumbnail(self.video_path, thumb_target, duration_sec=dur)
            tracks = detect_audio_tracks(
                self.video_path,
                probe["ses_akislari"],
                quick_scan=True,
                duration_sec=dur,
            )
            self.inspected.emit(
                str(self.video_path),
                probe,
                tracks,
                str(thumb_res) if thumb_res else "",
            )
        except Exception as exc:
            self.failed.emit(str(exc))


class ProcessingWorker(QThread):
    """Thin background QThread wrapper around headless core.pipeline functions."""

    progress = Signal(int, str, dict)
    completed = Signal(str, dict)
    cancelled = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        mode: str,
        video_path: Path,
        settings: UserSettings,
        txt_labels: dict[str, str],
        mic_track: int | None = None,
        game_track: int | None = None,
        secondary_speech_track: int | None = None,
        edit_note: str = "",
        gemini_error_labels: dict[str, str] | None = None,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.video_path = video_path
        self.settings = settings
        self.txt_labels = txt_labels
        self.mic_track = mic_track
        self.game_track = game_track
        self.secondary_speech_track = secondary_speech_track
        self.edit_note = edit_note
        self.gemini_error_labels = gemini_error_labels or {}
        self.controller = ProcessController()

    def request_cancel(self) -> None:
        self.controller.cancel()

    def run(self) -> None:
        try:
            self.controller.check_cancelled(self.mode)
            if self.mode == "rough_cut":
                cfg = RoughCutConfig(
                    output_dir=self.settings.resolved_output_dir(),
                    speech_lang=self.settings.speech_lang,
                    hardware=self.settings.hardware,
                    editor_format=normalize_editor_format(self.settings.editor_format),
                    cut_profile=self.settings.cut_profile,
                    use_custom_cut=self.settings.use_custom_cut,
                    custom_pad_start=self.settings.custom_pad_start,
                    custom_pad_end=self.settings.custom_pad_end,
                    custom_max_silence=self.settings.custom_max_silence,
                    custom_merge_gap=self.settings.custom_merge_gap,
                    custom_action_pre=self.settings.custom_action_pre,
                    custom_action_post=self.settings.custom_action_post,
                    custom_control_max=self.settings.custom_control_max,
                    initial_prompt=self.settings.initial_prompt,
                    mic_track=self.mic_track,
                    game_track=self.game_track,
                    secondary_speech_track=self.secondary_speech_track,
                    model_name=self.settings.whisper_model,
                    video_encoder=normalize_shorts_video_encoder(
                        self.settings.shorts_video_encoder
                    ),
                )
                result = run_rough_cut_pipeline(
                    video_path=self.video_path,
                    config=cfg,
                    controller=self.controller,
                    progress_callback=self.progress.emit,
                )
                self.completed.emit("rough_cut", result)
            elif self.mode == "shorts":
                cfg_s = ShortsConfig(
                    output_dir=self.settings.resolved_output_dir(),
                    speech_lang=self.settings.speech_lang,
                    hardware=self.settings.hardware,
                    shorts_engine=self.settings.shorts_engine,
                    shorts_style=self.settings.shorts_style,
                    montage_game_profile=normalize_montage_game_profile(
                        self.settings.montage_game_profile
                    ),
                    framing_mode=self.settings.framing_mode,
                    shorts_output_mode=self.settings.shorts_output_mode,
                    ollama_model=self.settings.ollama_model,
                    ollama_url=self.settings.ollama_url,
                    gemini_api_key=self.settings.resolved_gemini_key(),
                    gemini_model=self.settings.gemini_model,
                    initial_prompt=self.settings.initial_prompt,
                    subtitle_margin_v=self.settings.subtitle_margin_v,
                    txt_labels=self.txt_labels,
                    mic_track=self.mic_track,
                    game_track=self.game_track,
                    secondary_speech_track=self.secondary_speech_track,
                    model_name=self.settings.whisper_model,
                    video_encoder=normalize_shorts_video_encoder(
                        self.settings.shorts_video_encoder
                    ),
                )
                result = run_shorts_pipeline(
                    video_path=self.video_path,
                    config=cfg_s,
                    controller=self.controller,
                    progress_callback=self.progress.emit,
                )
                self.completed.emit("shorts", result)
            elif self.mode == "ai_edit":
                cfg_ai = AIEditConfig(
                    output_dir=self.settings.resolved_output_dir(),
                    aggressiveness=self.settings.ai_edit_aggressiveness,
                    output_mode=self.settings.ai_edit_output_mode,
                    edit_note=self.edit_note,
                    ai_engine=self.settings.shorts_engine,
                    ollama_model=self.settings.ollama_model,
                    gemini_api_key=self.settings.resolved_gemini_key(),
                    gemini_model=self.settings.gemini_model,
                    export_format=normalize_editor_format(self.settings.editor_format),
                    speech_lang=self.settings.speech_lang,
                    hardware=self.settings.hardware,
                    initial_prompt=self.settings.initial_prompt,
                    speech_track=self.mic_track,
                    secondary_speech_track=self.secondary_speech_track,
                    game_track=self.game_track,
                    model_name=self.settings.whisper_model,
                    ollama_url=self.settings.ollama_url,
                )
                result = run_ai_edit_pipeline(
                    video_path=self.video_path,
                    config=cfg_ai,
                    controller=self.controller,
                    progress_callback=self.progress.emit,
                )
                self.completed.emit("ai_edit", result)
            else:
                raise ValueError(f"Unsupported mode: {self.mode}")
        except OperationCancelled as exc:
            self.controller.cleanup_artifacts()
            self.controller.log_cancelled(exc.stage)
            self.cancelled.emit(exc.stage)
        except GeminiAPIError as exc:
            if self.controller.is_cancelled:
                self.controller.cleanup_artifacts()
                self.controller.log_cancelled()
                self.cancelled.emit(self.controller.cancelled_stage)
            else:
                tpl = self.gemini_error_labels.get(exc.locale_key)
                msg = tpl.format(detail=exc.detail) if tpl else str(exc)
                self.failed.emit(msg)
        except Exception as exc:
            if self.controller.is_cancelled:
                self.controller.cleanup_artifacts()
                self.controller.log_cancelled()
                self.cancelled.emit(self.controller.cancelled_stage)
            else:
                self.failed.emit(str(exc))


class TrackPickerDialog(QDialog):
    """Lightweight pop-up when the user clicks the audio track pill to override track roles."""

    def __init__(
        self,
        tracks: list[dict[str, Any]],
        current_game_no: int,
        current_mic_no: int,
        i18n: I18n,
        current_secondary_no: int | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.i18n = i18n
        self.tracks = tracks
        self.selected_game = current_game_no
        self.selected_mic = current_mic_no
        self.selected_secondary = current_secondary_no

        self.setWindowTitle(self.i18n.t("track_picker_title"))
        if APP_ICON_PATH.is_file():
            self.setWindowIcon(QIcon(str(APP_ICON_PATH)))
        self.setMinimumWidth(420)
        self.setModal(True)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(14)

        form = QFormLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(10)

        self.combo_game = QComboBox()
        self.combo_mic = QComboBox()
        self.combo_secondary = QComboBox()
        self.combo_secondary.addItem(self.i18n.t("track_none_option"), None)

        role_map = {
            "mikrofon": self.i18n.t("role_mic"),
            "oyun": self.i18n.t("role_game"),
            "discord": self.i18n.t("role_discord"),
            "mikrofon_ve_oyun": f"{self.i18n.t('role_game')}+{self.i18n.t('role_mic')}",
            "miks": self.i18n.t("role_mix"),
            "bos": self.i18n.t("role_empty"),
        }

        for t in tracks:
            no = int(t["kanal_no"])
            role_txt = role_map.get(str(t.get("rol", "")), self.i18n.t("role_active"))
            item_txt = self.i18n.t("track_item_fmt", no=no, name=t["ad"], role=role_txt)
            self.combo_game.addItem(item_txt, no)
            self.combo_mic.addItem(item_txt, no)
            self.combo_secondary.addItem(item_txt, no)

        idx_g = self.combo_game.findData(current_game_no)
        if idx_g >= 0:
            self.combo_game.setCurrentIndex(idx_g)
        idx_m = self.combo_mic.findData(current_mic_no)
        if idx_m >= 0:
            self.combo_mic.setCurrentIndex(idx_m)
        if current_secondary_no is not None:
            idx_s = self.combo_secondary.findData(current_secondary_no)
            if idx_s >= 0:
                self.combo_secondary.setCurrentIndex(idx_s)
        else:
            self.combo_secondary.setCurrentIndex(0)

        form.addRow(self.i18n.t("track_game_label"), self.combo_game)
        form.addRow(self.i18n.t("track_mic_label"), self.combo_mic)
        form.addRow(self.i18n.t("track_secondary_label"), self.combo_secondary)
        lay.addLayout(form)

        btns = QHBoxLayout()
        btns.addStretch(1)
        btn_cancel = QPushButton(self.i18n.t("btn_cancel"))
        btn_cancel.setObjectName("SecondaryBtn")
        btn_cancel.clicked.connect(self.reject)
        btns.addWidget(btn_cancel)

        btn_save = QPushButton(self.i18n.t("btn_save"))
        btn_save.setObjectName("PrimaryStartBtn")
        btn_save.clicked.connect(self._on_accept)
        btns.addWidget(btn_save)
        lay.addLayout(btns)

    def _on_accept(self) -> None:
        g = int(self.combo_game.currentData() or 1)
        m = int(self.combo_mic.currentData() or 1)
        s_raw = self.combo_secondary.currentData()
        s = int(s_raw) if s_raw is not None else None

        active_count = sum(1 for t in self.tracks if not t.get("bos_mu"))
        has_conflict = (s is not None and len({g, m, s}) < 3) or (active_count >= 2 and g == m)
        if has_conflict:
            QMessageBox.warning(
                self,
                self.i18n.t("track_picker_title"),
                self.i18n.t("track_conflict_error"),
            )
            return

        self.selected_game = g
        self.selected_mic = m
        self.selected_secondary = s
        self.accept()


class DropZoneFrame(QFrame):
    """Dashed drag-and-drop & click-to-browse container (zero file copying)."""

    file_dropped = Signal(str)
    clicked_empty = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("DropZone")
        self.setAcceptDrops(True)
        self._has_file = False

    def set_has_file(self, has_file: bool) -> None:
        self._has_file = has_file
        self.setProperty("hasFile", "true" if has_file else "false")
        self.setCursor(
            Qt.CursorShape.ArrowCursor if has_file else Qt.CursorShape.PointingHandCursor
        )
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, event) -> None:
        if not self._has_file and event.button() == Qt.MouseButton.LeftButton:
            self.clicked_empty.emit()
        super().mousePressEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                local = url.toLocalFile()
                if local and Path(local).suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS:
                    self.setProperty("dragOver", "true")
                    self.style().unpolish(self)
                    self.style().polish(self)
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self.setProperty("dragOver", "false")
        self.style().unpolish(self)
        self.style().polish(self)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.setProperty("dragOver", "false")
        self.style().unpolish(self)
        self.style().polish(self)
        for url in event.mimeData().urls():
            local = url.toLocalFile()
            if local and Path(local).suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS:
                self.file_dropped.emit(local)
                event.acceptProposedAction()
                return
        event.ignore()


class KlipTaktWindow(QMainWindow):
    """Minimal 3-block Dark-Glass HUD Main Window."""

    def __init__(self) -> None:
        super().__init__()
        self.settings = UserSettings.load()
        self.i18n = I18n(self.settings.ui_lang)

        self.active_mode = "rough_cut"  # "rough_cut" | "shorts" | "ai_edit"
        self.current_video: Path | None = None
        self.current_probe: dict[str, Any] = {}
        self.current_tracks: list[dict[str, Any]] = []
        self.mic_track_no: int | None = None
        self.game_track_no: int | None = None
        self.secondary_speech_track_no: int | None = None
        self.last_output_dir: Path = self.settings.resolved_output_dir()

        self._inspect_worker: MediaInspectWorker | None = None
        self._proc_worker: ProcessingWorker | None = None
        self._is_cancelling: bool = False

        self.setWindowTitle(self.i18n.t("app_title"))
        if APP_ICON_PATH.is_file():
            self.setWindowIcon(QIcon(str(APP_ICON_PATH)))
        self.setMinimumSize(820, 560)
        self.resize(920, 660)

        self._build_hud()
        self._retranslate_ui()
        self._apply_mode_visuals()

    @staticmethod
    def _set_seg_active(buttons: dict[str, QPushButton], active_code: str) -> None:
        for code, btn in buttons.items():
            btn.setProperty("active", "true" if code == active_code else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _make_seg_group(
        self,
        codes: tuple[str, ...],
        on_click_factory,
    ) -> tuple[QFrame, dict[str, QPushButton]]:
        frame = QFrame()
        frame.setObjectName("SegGroup")
        lay = QHBoxLayout(frame)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(3)
        btn_map: dict[str, QPushButton] = {}
        for code in codes:
            btn = QPushButton()
            btn.setObjectName("SegBtn")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.clicked.connect(on_click_factory(code))
            lay.addWidget(btn, 1)
            btn_map[code] = btn
        return frame, btn_map

    def _build_hud(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(24, 18, 24, 18)
        root.setSpacing(14)

        # ==================== 1. TOP BAR ====================
        top_bar = QHBoxLayout()
        top_bar.setSpacing(10)

        brand_row = QHBoxLayout()
        brand_row.setSpacing(8)
        self.lbl_brand = QLabel("KlipTakt")
        self.lbl_brand.setStyleSheet(
            "font-size: 20px; font-weight: 800; letter-spacing: 0.5px; color: #F8FAFC;"
        )
        brand_row.addWidget(self.lbl_brand)

        self.lbl_version = QLabel(APP_VERSION)
        self.lbl_version.setObjectName("VersionBadge")
        brand_row.addWidget(self.lbl_version, 0, Qt.AlignmentFlag.AlignVCenter)
        top_bar.addLayout(brand_row)
        top_bar.addStretch(1)

        # 3-Way Neon Segmented Mode Switch: Rough Cut | AI Edit | Shorts
        seg_frame = QFrame()
        seg_frame.setObjectName("SegmentedBar")
        seg_lay = QHBoxLayout(seg_frame)
        seg_lay.setContentsMargins(4, 4, 4, 4)
        seg_lay.setSpacing(5)

        self.btn_mode_rough = QPushButton()
        self.btn_mode_rough.setObjectName("ModeTab")
        self.btn_mode_rough.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_mode_rough.clicked.connect(lambda: self._switch_mode("rough_cut"))
        seg_lay.addWidget(self.btn_mode_rough)

        self.btn_mode_ai_edit = QPushButton()
        self.btn_mode_ai_edit.setObjectName("ModeTab")
        self.btn_mode_ai_edit.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_mode_ai_edit.clicked.connect(lambda: self._switch_mode("ai_edit"))
        seg_lay.addWidget(self.btn_mode_ai_edit)

        self.btn_mode_shorts = QPushButton()
        self.btn_mode_shorts.setObjectName("ModeTab")
        self.btn_mode_shorts.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_mode_shorts.clicked.connect(lambda: self._switch_mode("shorts"))
        seg_lay.addWidget(self.btn_mode_shorts)

        glow = QGraphicsDropShadowEffect(self)
        glow.setBlurRadius(22)
        glow.setOffset(0, 0)
        glow.setColor(QColor(34, 211, 238, 60))
        seg_frame.setGraphicsEffect(glow)

        top_bar.addWidget(seg_frame)
        top_bar.addStretch(1)

        right_bar = QHBoxLayout()
        right_bar.setSpacing(8)
        self.btn_lang_badge = QPushButton()
        self.btn_lang_badge.setObjectName("LangBadgePill")
        self.btn_lang_badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_lang_badge.clicked.connect(self._open_settings)
        right_bar.addWidget(self.btn_lang_badge)

        self.btn_ai_status = QPushButton()
        self.btn_ai_status.setObjectName("AiStatusPill")
        self.btn_ai_status.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ai_status.clicked.connect(self._on_ai_status_clicked)
        right_bar.addWidget(self.btn_ai_status)

        self.btn_settings = QPushButton("⚙")
        self.btn_settings.setObjectName("GearButton")
        self.btn_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_settings.clicked.connect(self._open_settings)
        right_bar.addWidget(self.btn_settings)
        top_bar.addLayout(right_bar)

        root.addLayout(top_bar)

        # ==================== 2. SCROLLABLE CARDS AREA ====================
        self.mid_scroll = QScrollArea()
        self.mid_scroll.setObjectName("HudScroll")
        self.mid_scroll.setWidgetResizable(True)
        self.mid_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.mid_scroll.setFrameShape(QFrame.Shape.NoFrame)

        mid_outer = QWidget()
        outer_lay = QHBoxLayout(mid_outer)
        outer_lay.setContentsMargins(4, 10, 4, 10)
        outer_lay.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        self.mid_inner = QWidget()
        self.mid_inner.setMaximumWidth(1120)
        self.mid_inner.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        mid_lay = QVBoxLayout(self.mid_inner)
        mid_lay.setContentsMargins(2, 6, 2, 6)
        mid_lay.setSpacing(14)

        # --- Card 1: Media & Audio Channels ---
        self.drop_zone = DropZoneFrame()
        self.drop_zone.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.drop_zone.setMinimumHeight(148)
        self.drop_zone.clicked_empty.connect(self._browse_video)
        self.drop_zone.file_dropped.connect(self._load_video_path)

        dz_lay = QVBoxLayout(self.drop_zone)
        dz_lay.setContentsMargins(18, 16, 18, 16)

        self.center_stack = QStackedWidget()

        # Page 0: Empty Drop Prompt
        empty_page = QWidget()
        empty_page.setStyleSheet("background: transparent;")
        ep_lay = QVBoxLayout(empty_page)
        ep_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ep_lay.setSpacing(6)

        icon_lbl = QLabel("🎬")
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setStyleSheet("font-size: 32px;")
        ep_lay.addWidget(icon_lbl)

        self.lbl_drop_title = QLabel()
        self.lbl_drop_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_drop_title.setWordWrap(True)
        self.lbl_drop_title.setStyleSheet("font-size: 14.5px; font-weight: 600; color: #F1F5F9;")
        ep_lay.addWidget(self.lbl_drop_title)

        self.lbl_drop_sub = QLabel()
        self.lbl_drop_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_drop_sub.setWordWrap(True)
        self.lbl_drop_sub.setStyleSheet("font-size: 11.5px; color: #64748B;")
        ep_lay.addWidget(self.lbl_drop_sub)

        self.center_stack.addWidget(empty_page)

        # Page 1: Loaded File Card + Recessed Audio Channels Strip
        loaded_page = QWidget()
        loaded_page.setStyleSheet("background: transparent;")
        lp_lay = QVBoxLayout(loaded_page)
        lp_lay.setContentsMargins(0, 0, 0, 0)
        lp_lay.setSpacing(12)

        top_file_row = QHBoxLayout()
        top_file_row.setSpacing(14)

        self.lbl_thumb = QLabel()
        self.lbl_thumb.setFixedSize(120, 68)
        self.lbl_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_thumb.setStyleSheet(
            "background-color: #0F172A; border: 1px solid rgba(148,163,184,0.2); "
            "border-radius: 8px; color: #475569; font-size: 20px;"
        )
        self.lbl_thumb.setText("▶")
        top_file_row.addWidget(self.lbl_thumb)

        meta_lay = QVBoxLayout()
        meta_lay.setSpacing(4)
        self.lbl_file_name = QLabel()
        self.lbl_file_name.setStyleSheet("font-size: 14.5px; font-weight: 700; color: #F8FAFC;")
        self.lbl_file_name.setWordWrap(True)
        meta_lay.addWidget(self.lbl_file_name)

        self.lbl_file_duration = QLabel()
        self.lbl_file_duration.setStyleSheet("font-size: 12px; color: #94A3B8;")
        meta_lay.addWidget(self.lbl_file_duration)
        meta_lay.addStretch(1)
        top_file_row.addLayout(meta_lay, 1)

        self.btn_remove_file = QPushButton("×")
        self.btn_remove_file.setObjectName("RemoveFileBtn")
        self.btn_remove_file.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_remove_file.clicked.connect(self._clear_video)
        top_file_row.addWidget(self.btn_remove_file, 0, Qt.AlignmentFlag.AlignTop)
        lp_lay.addLayout(top_file_row)

        audio_strip = QFrame()
        audio_strip.setObjectName("AudioStrip")
        as_lay = QHBoxLayout(audio_strip)
        as_lay.setContentsMargins(14, 10, 12, 10)
        as_lay.setSpacing(12)

        as_text = QVBoxLayout()
        as_text.setSpacing(2)
        self.lbl_audio_strip_title = QLabel()
        self.lbl_audio_strip_title.setStyleSheet("font-size: 11px; font-weight: 700; color: #64748B;")
        as_text.addWidget(self.lbl_audio_strip_title)

        self.lbl_audio_strip_value = QLabel()
        self.lbl_audio_strip_value.setStyleSheet("font-size: 12.5px; font-weight: 600; color: #E2E8F0;")
        self.lbl_audio_strip_value.setWordWrap(True)
        as_text.addWidget(self.lbl_audio_strip_value)
        as_lay.addLayout(as_text, 1)

        self.btn_track_summary = QPushButton()
        self.btn_track_summary.setObjectName("AudioMapBtn")
        self.btn_track_summary.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_track_summary.clicked.connect(self._open_track_picker)
        as_lay.addWidget(self.btn_track_summary, 0, Qt.AlignmentFlag.AlignVCenter)
        lp_lay.addWidget(audio_strip)

        self.center_stack.addWidget(loaded_page)
        dz_lay.addWidget(self.center_stack)
        mid_lay.addWidget(self.drop_zone)

        # --- Card 2: Dynamic Mode Parameters ---
        self.param_card = QFrame()
        self.param_card.setObjectName("ParamCard")
        self.param_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        pc_lay = QVBoxLayout(self.param_card)
        pc_lay.setContentsMargins(18, 16, 18, 16)
        pc_lay.setSpacing(12)

        self.lbl_param_eyebrow = QLabel()
        self.lbl_param_eyebrow.setObjectName("SectionEyebrow")
        pc_lay.addWidget(self.lbl_param_eyebrow)

        self.param_stack = QStackedWidget()

        # Page 0: Rough Cut Parameters
        rough_page = QWidget()
        rough_page.setStyleSheet("background: transparent;")
        rp_lay = QHBoxLayout(rough_page)
        rp_lay.setContentsMargins(0, 0, 0, 0)
        rp_lay.setSpacing(10)

        box_r_prof = QFrame()
        box_r_prof.setObjectName("MiniParamBox")
        brp_lay = QVBoxLayout(box_r_prof)
        brp_lay.setContentsMargins(14, 12, 14, 12)
        brp_lay.setSpacing(8)
        self.lbl_rough_profile_title = QLabel()
        self.lbl_rough_profile_title.setObjectName("ParamTitle")
        brp_lay.addWidget(self.lbl_rough_profile_title)
        r_prof_grp, self.btns_rough_profile = self._make_seg_group(
            ("tight", "balanced", "relaxed"),
            lambda c: lambda: self._set_rough_profile(c),
        )
        brp_lay.addWidget(r_prof_grp)
        self.lbl_rough_profile_desc = QLabel()
        self.lbl_rough_profile_desc.setObjectName("ParamDesc")
        self.lbl_rough_profile_desc.setWordWrap(True)
        brp_lay.addWidget(self.lbl_rough_profile_desc)
        brp_lay.addStretch(1)
        rp_lay.addWidget(box_r_prof, 1)

        box_r_ed = QFrame()
        box_r_ed.setObjectName("MiniParamBox")
        bre_lay = QVBoxLayout(box_r_ed)
        bre_lay.setContentsMargins(14, 12, 14, 12)
        bre_lay.setSpacing(8)
        self.lbl_rough_editor_title = QLabel()
        self.lbl_rough_editor_title.setObjectName("ParamTitle")
        bre_lay.addWidget(self.lbl_rough_editor_title)
        r_ed_grp, self.btns_rough_editor = self._make_seg_group(
            ("davinci", "premiere", "both"),
            lambda c: lambda: self._set_editor_format(c),
        )
        bre_lay.addWidget(r_ed_grp)
        self.lbl_rough_editor_desc = QLabel()
        self.lbl_rough_editor_desc.setObjectName("ParamDesc")
        self.lbl_rough_editor_desc.setWordWrap(True)
        bre_lay.addWidget(self.lbl_rough_editor_desc)
        bre_lay.addStretch(1)
        rp_lay.addWidget(box_r_ed, 1)

        self.param_stack.addWidget(rough_page)

        # Page 1: AI Edit Parameters
        ai_page = QWidget()
        ai_page.setStyleSheet("background: transparent;")
        ap_lay = QVBoxLayout(ai_page)
        ap_lay.setContentsMargins(0, 0, 0, 0)
        ap_lay.setSpacing(12)

        ai_grid = QGridLayout()
        ai_grid.setContentsMargins(0, 0, 0, 0)
        ai_grid.setHorizontalSpacing(10)
        ai_grid.setVerticalSpacing(10)
        ai_grid.setColumnStretch(0, 1)
        ai_grid.setColumnStretch(1, 1)

        box_ai_agg = QFrame()
        box_ai_agg.setObjectName("MiniParamBox")
        baa_lay = QVBoxLayout(box_ai_agg)
        baa_lay.setContentsMargins(14, 12, 14, 12)
        baa_lay.setSpacing(8)
        self.lbl_ai_agg_title = QLabel()
        self.lbl_ai_agg_title.setObjectName("ParamTitle")
        baa_lay.addWidget(self.lbl_ai_agg_title)
        ai_agg_grp, self.btns_ai_agg = self._make_seg_group(
            ("light", "balanced", "strict"),
            lambda c: lambda: self._set_ai_agg(c),
        )
        baa_lay.addWidget(ai_agg_grp)
        self.lbl_ai_agg_desc = QLabel()
        self.lbl_ai_agg_desc.setObjectName("ParamDesc")
        self.lbl_ai_agg_desc.setWordWrap(True)
        baa_lay.addWidget(self.lbl_ai_agg_desc)
        baa_lay.addStretch(1)
        ai_grid.addWidget(box_ai_agg, 0, 0)

        box_ai_mode = QFrame()
        box_ai_mode.setObjectName("MiniParamBox")
        bam_lay = QVBoxLayout(box_ai_mode)
        bam_lay.setContentsMargins(14, 12, 14, 12)
        bam_lay.setSpacing(8)
        self.lbl_ai_mode_title = QLabel()
        self.lbl_ai_mode_title.setObjectName("ParamTitle")
        bam_lay.addWidget(self.lbl_ai_mode_title)
        ai_mode_grp, self.btns_ai_output_mode = self._make_seg_group(
            ("cut", "disable"),
            lambda c: lambda: self._set_ai_output_mode(c),
        )
        bam_lay.addWidget(ai_mode_grp)
        self.lbl_ai_mode_desc = QLabel()
        self.lbl_ai_mode_desc.setObjectName("ParamDesc")
        self.lbl_ai_mode_desc.setWordWrap(True)
        bam_lay.addWidget(self.lbl_ai_mode_desc)
        bam_lay.addStretch(1)
        ai_grid.addWidget(box_ai_mode, 0, 1)

        box_ai_ed = QFrame()
        box_ai_ed.setObjectName("MiniParamBox")
        bae_lay = QVBoxLayout(box_ai_ed)
        bae_lay.setContentsMargins(14, 12, 14, 12)
        bae_lay.setSpacing(8)
        self.lbl_ai_editor_title = QLabel()
        self.lbl_ai_editor_title.setObjectName("ParamTitle")
        bae_lay.addWidget(self.lbl_ai_editor_title)
        ai_ed_grp, self.btns_ai_editor = self._make_seg_group(
            ("davinci", "premiere", "both"),
            lambda c: lambda: self._set_editor_format(c),
        )
        bae_lay.addWidget(ai_ed_grp)
        self.lbl_ai_editor_desc = QLabel()
        self.lbl_ai_editor_desc.setObjectName("ParamDesc")
        self.lbl_ai_editor_desc.setWordWrap(True)
        bae_lay.addWidget(self.lbl_ai_editor_desc)
        bae_lay.addStretch(1)
        ai_grid.addWidget(box_ai_ed, 1, 0)

        # Disabled placeholder card for Game & Action Protection ("Soon")
        self.box_ai_action_placeholder = QFrame()
        self.box_ai_action_placeholder.setObjectName("MiniParamBoxDisabled")
        self.box_ai_action_placeholder.setEnabled(False)
        baap_lay = QVBoxLayout(self.box_ai_action_placeholder)
        baap_lay.setContentsMargins(14, 12, 14, 12)
        baap_lay.setSpacing(8)

        act_title_row = QHBoxLayout()
        act_title_row.setSpacing(6)
        self.lbl_ai_action_title = QLabel()
        self.lbl_ai_action_title.setObjectName("ParamTitle")
        act_title_row.addWidget(self.lbl_ai_action_title)
        act_title_row.addStretch(1)
        self.lbl_ai_action_soon = QLabel()
        self.lbl_ai_action_soon.setObjectName("SoonBadge")
        act_title_row.addWidget(self.lbl_ai_action_soon)
        baap_lay.addLayout(act_title_row)

        act_grp, self.btns_ai_action_placeholder = self._make_seg_group(
            ("off", "auto"),
            lambda c: lambda: None,
        )
        baap_lay.addWidget(act_grp)
        self.lbl_ai_action_desc = QLabel()
        self.lbl_ai_action_desc.setObjectName("ParamDesc")
        self.lbl_ai_action_desc.setWordWrap(True)
        baap_lay.addWidget(self.lbl_ai_action_desc)
        baap_lay.addStretch(1)
        ai_grid.addWidget(self.box_ai_action_placeholder, 1, 1)
        ap_lay.addLayout(ai_grid)

        # Full-width AI Edit Note
        note_wrap = QVBoxLayout()
        note_wrap.setSpacing(5)
        self.lbl_ai_note_title = QLabel()
        self.lbl_ai_note_title.setObjectName("ParamTitle")
        note_wrap.addWidget(self.lbl_ai_note_title)

        self.edit_ai_note = QLineEdit()
        self.edit_ai_note.setClearButtonEnabled(True)
        note_wrap.addWidget(self.edit_ai_note)

        self.lbl_ai_note_hint = QLabel()
        self.lbl_ai_note_hint.setObjectName("ParamDesc")
        self.lbl_ai_note_hint.setWordWrap(True)
        note_wrap.addWidget(self.lbl_ai_note_hint)
        ap_lay.addLayout(note_wrap)

        self.lbl_ai_edit_hint = QLabel()
        self.lbl_ai_edit_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_ai_edit_hint.setWordWrap(True)
        self.lbl_ai_edit_hint.setStyleSheet("font-size: 11.5px; color: #7DD3FC;")
        ap_lay.addWidget(self.lbl_ai_edit_hint)

        self.param_stack.addWidget(ai_page)

        # Page 2: Shorts Parameters
        shorts_page = QWidget()
        shorts_page.setStyleSheet("background: transparent;")
        sp_lay = QHBoxLayout(shorts_page)
        sp_lay.setContentsMargins(0, 0, 0, 0)
        sp_lay.setSpacing(10)

        box_s_style = QFrame()
        box_s_style.setObjectName("MiniParamBox")
        bss_lay = QVBoxLayout(box_s_style)
        bss_lay.setContentsMargins(14, 12, 14, 12)
        bss_lay.setSpacing(8)
        self.lbl_shorts_style_title = QLabel()
        self.lbl_shorts_style_title.setObjectName("ParamTitle")
        bss_lay.addWidget(self.lbl_shorts_style_title)
        s_style_grp, self.btns_shorts_style = self._make_seg_group(
            ("story", "montage"),
            lambda c: lambda: self._set_shorts_style(c),
        )
        bss_lay.addWidget(s_style_grp)
        self.lbl_shorts_style_desc = QLabel()
        self.lbl_shorts_style_desc.setObjectName("ParamDesc")
        self.lbl_shorts_style_desc.setWordWrap(True)
        bss_lay.addWidget(self.lbl_shorts_style_desc)
        bss_lay.addStretch(1)
        sp_lay.addWidget(box_s_style, 1)

        box_s_frame = QFrame()
        box_s_frame.setObjectName("MiniParamBox")
        bsf_outer = QVBoxLayout(box_s_frame)
        bsf_outer.setContentsMargins(14, 12, 14, 12)
        bsf_outer.setSpacing(0)

        self.shorts_mid_stack = QStackedWidget()
        self.shorts_mid_stack.setStyleSheet("background: transparent;")

        # Middle Card Page 0: Smart Framing (Story mode)
        self.shorts_framing_page = QWidget()
        self.shorts_framing_page.setStyleSheet("background: transparent;")
        bsf_lay = QVBoxLayout(self.shorts_framing_page)
        bsf_lay.setContentsMargins(0, 0, 0, 0)
        bsf_lay.setSpacing(8)
        self.lbl_shorts_framing_title = QLabel()
        self.lbl_shorts_framing_title.setObjectName("ParamTitle")
        bsf_lay.addWidget(self.lbl_shorts_framing_title)
        s_frame_grp, self.btns_shorts_framing = self._make_seg_group(
            ("center", "podcast", "split_facecam"),
            lambda c: lambda: self._set_shorts_framing(c),
        )
        bsf_lay.addWidget(s_frame_grp)
        self.lbl_shorts_framing_desc = QLabel()
        self.lbl_shorts_framing_desc.setObjectName("ParamDesc")
        self.lbl_shorts_framing_desc.setWordWrap(True)
        bsf_lay.addWidget(self.lbl_shorts_framing_desc)
        bsf_lay.addStretch(1)
        self.shorts_mid_stack.addWidget(self.shorts_framing_page)

        # Middle Card Page 1: Montage Game Profile (Montage mode)
        self.shorts_game_profile_page = QWidget()
        self.shorts_game_profile_page.setStyleSheet("background: transparent;")
        bsg_lay = QVBoxLayout(self.shorts_game_profile_page)
        bsg_lay.setContentsMargins(0, 0, 0, 0)
        bsg_lay.setSpacing(8)
        self.lbl_shorts_game_profile_title = QLabel()
        self.lbl_shorts_game_profile_title.setObjectName("ParamTitle")
        bsg_lay.addWidget(self.lbl_shorts_game_profile_title)
        s_prof_grp, self.btns_shorts_game_profile = self._make_seg_group(
            ("generic", "war_thunder"),
            lambda c: lambda: self._set_montage_game_profile(c),
        )
        bsg_lay.addWidget(s_prof_grp)
        self.lbl_shorts_game_profile_desc = QLabel()
        self.lbl_shorts_game_profile_desc.setObjectName("ParamDesc")
        self.lbl_shorts_game_profile_desc.setWordWrap(True)
        bsg_lay.addWidget(self.lbl_shorts_game_profile_desc)
        bsg_lay.addStretch(1)
        self.shorts_mid_stack.addWidget(self.shorts_game_profile_page)

        bsf_outer.addWidget(self.shorts_mid_stack)
        sp_lay.addWidget(box_s_frame, 1)

        box_s_out = QFrame()
        box_s_out.setObjectName("MiniParamBox")
        bso_lay = QVBoxLayout(box_s_out)
        bso_lay.setContentsMargins(14, 12, 14, 12)
        bso_lay.setSpacing(8)
        self.lbl_shorts_output_title = QLabel()
        self.lbl_shorts_output_title.setObjectName("ParamTitle")
        bso_lay.addWidget(self.lbl_shorts_output_title)
        self.combo_shorts_output = QComboBox()
        self.combo_shorts_output.currentIndexChanged.connect(self._on_shorts_output_changed)
        bso_lay.addWidget(self.combo_shorts_output)
        self.lbl_shorts_output_desc = QLabel()
        self.lbl_shorts_output_desc.setObjectName("ParamDesc")
        self.lbl_shorts_output_desc.setWordWrap(True)
        bso_lay.addWidget(self.lbl_shorts_output_desc)
        bso_lay.addStretch(1)
        sp_lay.addWidget(box_s_out, 1)

        self.param_stack.addWidget(shorts_page)

        pc_lay.addWidget(self.param_stack)
        mid_lay.addWidget(self.param_card)
        mid_lay.addStretch(1)

        outer_lay.addWidget(self.mid_inner, 1)
        self.mid_scroll.setWidget(mid_outer)
        root.addWidget(self.mid_scroll, 1)

        # ==================== 3. BOTTOM ACTION / PROGRESS / SUMMARY ====================
        self.bottom_stack = QStackedWidget()
        self.bottom_stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        # State 0: Idle -> Gradient Start Button + 1-line mode info
        idle_box = QWidget()
        idle_lay = QVBoxLayout(idle_box)
        idle_lay.setContentsMargins(0, 0, 0, 0)
        idle_lay.setSpacing(8)

        self.btn_start = QPushButton()
        self.btn_start.setObjectName("PrimaryStartBtn")
        self.btn_start.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_start.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_start.clicked.connect(self._start_processing)
        idle_lay.addWidget(self.btn_start)

        self.lbl_bottom_info = QLabel()
        self.lbl_bottom_info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_bottom_info.setWordWrap(True)
        self.lbl_bottom_info.setStyleSheet("color: #94A3B8; font-size: 12px;")
        idle_lay.addWidget(self.lbl_bottom_info)

        self.bottom_stack.addWidget(idle_box)

        # State 1: Running -> Live Progress Bar + Status Text
        run_box = QWidget()
        run_lay = QVBoxLayout(run_box)
        run_lay.setContentsMargins(0, 4, 0, 4)
        run_lay.setSpacing(10)

        self.lbl_progress_status = QLabel()
        self.lbl_progress_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_progress_status.setStyleSheet("color: #7DD3FC; font-weight: 600; font-size: 13px;")
        run_lay.addWidget(self.lbl_progress_status)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        self.btn_cancel = QPushButton()
        self.btn_cancel.setObjectName("CancelDangerBtn")
        self.btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_cancel.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.btn_cancel.clicked.connect(self._cancel_processing)

        prog_row = QHBoxLayout()
        prog_row.setContentsMargins(0, 0, 0, 0)
        prog_row.setSpacing(10)
        prog_row.addWidget(self.progress_bar, 1)
        prog_row.addWidget(self.btn_cancel, 0, Qt.AlignmentFlag.AlignVCenter)
        run_lay.addLayout(prog_row)

        self.bottom_stack.addWidget(run_box)

        # State 2: Completed -> Summary + 'Open Output Folder' Button
        done_box = QWidget()
        done_lay = QVBoxLayout(done_box)
        done_lay.setContentsMargins(0, 0, 0, 0)
        done_lay.setSpacing(10)

        self.lbl_done_summary = QLabel()
        self.lbl_done_summary.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_done_summary.setWordWrap(True)
        self.lbl_done_summary.setStyleSheet("color: #34D399; font-size: 13px; font-weight: 700;")
        done_lay.addWidget(self.lbl_done_summary)

        done_btns = QHBoxLayout()
        done_btns.setSpacing(10)

        self.btn_open_output = QPushButton()
        self.btn_open_output.setObjectName("PrimaryStartBtn")
        self.btn_open_output.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open_output.clicked.connect(self._open_output_folder)
        done_btns.addWidget(self.btn_open_output, 1)

        self.btn_run_again = QPushButton()
        self.btn_run_again.setObjectName("SecondaryBtn")
        self.btn_run_again.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_run_again.clicked.connect(lambda: self.bottom_stack.setCurrentIndex(0))
        done_btns.addWidget(self.btn_run_again)

        done_lay.addLayout(done_btns)
        self.bottom_stack.addWidget(done_box)

        root.addWidget(self.bottom_stack)

    # ------------------------------------------------------------------
    # Localization & Mode Switching
    # ------------------------------------------------------------------

    def _retranslate_ui(self) -> None:
        self.setWindowTitle(self.i18n.t("app_title"))
        self.lbl_brand.setText(self.i18n.t("app_title"))
        self.lbl_version.setText(APP_VERSION)
        self.btn_mode_rough.setText(self.i18n.t("mode_rough_cut"))
        self.btn_mode_ai_edit.setText(self.i18n.t("mode_ai_edit"))
        self.btn_mode_shorts.setText(self.i18n.t("mode_shorts"))
        self.btn_lang_badge.setToolTip(self.i18n.t("lang_badge_tooltip"))
        self.btn_ai_status.setToolTip(self.i18n.t("ai_badge_tooltip"))
        self.btn_settings.setToolTip(self.i18n.t("settings_tooltip"))

        self.lbl_drop_title.setText(self.i18n.t("drop_title"))
        self.lbl_drop_sub.setText(self.i18n.t("drop_subtitle"))
        self.btn_remove_file.setToolTip(self.i18n.t("remove_file_tooltip"))
        self.lbl_audio_strip_title.setText(self.i18n.t("audio_strip_title"))
        self.btn_track_summary.setText(self.i18n.t("btn_map_audio_tracks"))
        self.btn_track_summary.setToolTip(self.i18n.t("track_summary_tooltip"))

        # Rough Cut params
        self.lbl_rough_profile_title.setText(self.i18n.t("rough_param_profile_title"))
        self.btns_rough_profile["tight"].setText(self.i18n.t("profile_tight"))
        self.btns_rough_profile["balanced"].setText(self.i18n.t("profile_balanced"))
        self.btns_rough_profile["relaxed"].setText(self.i18n.t("profile_relaxed"))
        self.lbl_rough_editor_title.setText(self.i18n.t("rough_param_editor_title"))
        self.btns_rough_editor["davinci"].setText("DaVinci")
        self.btns_rough_editor["premiere"].setText("Premiere")
        self.btns_rough_editor["both"].setText(self.i18n.t("rough_editor_short_both"))

        # AI Edit params
        self.lbl_ai_agg_title.setText(self.i18n.t("ai_param_agg_title"))
        self.btns_ai_agg["light"].setText(self.i18n.t("ai_edit_agg_light"))
        self.btns_ai_agg["balanced"].setText(self.i18n.t("ai_edit_agg_balanced"))
        self.btns_ai_agg["strict"].setText(self.i18n.t("ai_edit_agg_strict"))
        self.lbl_ai_mode_title.setText(self.i18n.t("ai_param_mode_title"))
        self.btns_ai_output_mode["cut"].setText(self.i18n.t("ai_edit_mode_cut"))
        self.btns_ai_output_mode["disable"].setText(self.i18n.t("ai_edit_mode_disable"))
        self.lbl_ai_editor_title.setText(self.i18n.t("rough_param_editor_title"))
        self.btns_ai_editor["davinci"].setText("DaVinci")
        self.btns_ai_editor["premiere"].setText("Premiere")
        self.btns_ai_editor["both"].setText(self.i18n.t("rough_editor_short_both"))
        self.lbl_ai_action_title.setText(self.i18n.t("ai_param_action_title"))
        self.lbl_ai_action_soon.setText(self.i18n.t("badge_soon"))
        self.btns_ai_action_placeholder["off"].setText(self.i18n.t("ai_action_off"))
        self.btns_ai_action_placeholder["auto"].setText(self.i18n.t("ai_action_auto_active"))
        self.lbl_ai_note_title.setText(self.i18n.t("ai_note_title"))
        self.edit_ai_note.setPlaceholderText(self.i18n.t("ai_edit_note_placeholder"))
        self.lbl_ai_note_hint.setText(self.i18n.t("ai_note_hint"))
        self.lbl_ai_edit_hint.setText(self.i18n.t("ai_edit_drop_hint"))

        # Shorts params
        self.lbl_shorts_style_title.setText(self.i18n.t("shorts_param_style_title"))
        self.btns_shorts_style["story"].setText(self.i18n.t("shorts_mode_short_story"))
        self.btns_shorts_style["montage"].setText(self.i18n.t("shorts_mode_short_montage"))
        self.lbl_shorts_framing_title.setText(self.i18n.t("shorts_param_framing_title"))
        self.btns_shorts_framing["center"].setText(self.i18n.t("shorts_framing_short_center"))
        self.btns_shorts_framing["podcast"].setText(self.i18n.t("shorts_framing_short_podcast"))
        self.btns_shorts_framing["split_facecam"].setText(
            self.i18n.t("shorts_framing_short_split_facecam")
        )
        self.lbl_shorts_game_profile_title.setText(
            self.i18n.t("shorts_param_game_profile_title")
        )
        self.btns_shorts_game_profile["generic"].setText(
            self.i18n.t("game_profile_short_generic")
        )
        self.btns_shorts_game_profile["war_thunder"].setText(
            self.i18n.t("game_profile_short_war_thunder")
        )
        self.lbl_shorts_output_title.setText(self.i18n.t("shorts_param_output_title"))
        self.combo_shorts_output.blockSignals(True)
        self.combo_shorts_output.clear()
        for code in (
            "mp4_only",
            "mp4_davinci",
            "mp4_premiere",
            "davinci_only",
            "premiere_only",
        ):
            self.combo_shorts_output.addItem(self.i18n.t(f"shorts_out_menu_{code}"), code)
        self.combo_shorts_output.blockSignals(False)

        self.btn_start.setText(self.i18n.t("btn_start"))
        self.btn_cancel.setText(self.i18n.t("btn_cancel_run"))
        self.btn_open_output.setText(self.i18n.t("btn_open_output"))
        self.btn_run_again.setText(self.i18n.t("btn_new_run"))

        self._refresh_lang_badge()
        self._refresh_ai_status_badge()
        self._refresh_track_pill_text()
        self._refresh_all_param_cards()
        self._apply_mode_visuals()

    def _switch_mode(self, mode: str) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            return
        self.active_mode = mode
        self._apply_mode_visuals()

        if self.bottom_stack.currentIndex() == 2:
            self.bottom_stack.setCurrentIndex(0)

        # Smart first-time Shorts Setup Wizard trigger
        if mode == "shorts" and not self.settings.shorts_wizard_completed:
            wiz = ShortsWizardDialog(self.settings, self.i18n, parent=self)
            wiz.exec()
            self._refresh_lang_badge()
            self._refresh_ai_status_badge()
            self._refresh_bottom_info_line()

    def _apply_mode_visuals(self) -> None:
        is_rough = self.active_mode == "rough_cut"
        is_ai_edit = self.active_mode == "ai_edit"
        is_shorts = self.active_mode == "shorts"

        self.btn_mode_rough.setProperty("active", "true" if is_rough else "false")
        self.btn_mode_ai_edit.setProperty("active", "true" if is_ai_edit else "false")
        self.btn_mode_shorts.setProperty("active", "true" if is_shorts else "false")
        for btn in (self.btn_mode_rough, self.btn_mode_ai_edit, self.btn_mode_shorts):
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        if is_rough:
            self.param_stack.setCurrentIndex(0)
            self.lbl_param_eyebrow.setText(self.i18n.t("section_rough_params"))
        elif is_ai_edit:
            self.param_stack.setCurrentIndex(1)
            self.lbl_param_eyebrow.setText(self.i18n.t("section_ai_edit_params"))
        elif is_shorts:
            self.param_stack.setCurrentIndex(2)
            self.lbl_param_eyebrow.setText(self.i18n.t("section_shorts_params"))

        self._refresh_all_param_cards()
        self._refresh_lang_badge()
        self._refresh_ai_status_badge()
        self._refresh_bottom_info_line()

    def _refresh_lang_badge(self) -> None:
        raw = (self.settings.speech_lang or "auto").strip().lower()
        code_txt = self.i18n.t("lang_badge_auto") if raw == "auto" else raw.upper()
        self.btn_lang_badge.setText(self.i18n.t("lang_badge_fmt", lang=code_txt))

    def _refresh_ai_status_badge(self) -> None:
        status, label_key, label_kwargs, tip_key, tip_kwargs = resolve_ai_status_badge(
            shorts_wizard_completed=self.settings.shorts_wizard_completed,
            shorts_engine=self.settings.shorts_engine,
            ollama_model=self.settings.ollama_model,
            gemini_model=self.settings.gemini_model,
            has_gemini_key=bool(self.settings.resolved_gemini_key()),
        )
        label = self.i18n.t(label_key, **label_kwargs)
        self.btn_ai_status.setProperty("status", status)
        self.btn_ai_status.setText(f"●  {label}")
        self.btn_ai_status.setToolTip(self.i18n.t(tip_key, **tip_kwargs))
        self.btn_ai_status.style().unpolish(self.btn_ai_status)
        self.btn_ai_status.style().polish(self.btn_ai_status)

    def _on_ai_status_clicked(self) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            return
        wiz = ShortsWizardDialog(self.settings, self.i18n, parent=self)
        wiz.exec()
        self._refresh_lang_badge()
        self._refresh_ai_status_badge()
        self._refresh_bottom_info_line()

    def _refresh_all_param_cards(self) -> None:
        # Rough Cut
        r_prof = (
            self.settings.cut_profile
            if self.settings.cut_profile in ("tight", "balanced", "relaxed")
            else "relaxed"
        )
        self._set_seg_active(self.btns_rough_profile, r_prof)
        self.lbl_rough_profile_desc.setText(self.i18n.t(f"rough_profile_desc_{r_prof}"))

        r_ed = normalize_editor_format(self.settings.editor_format)
        self._set_seg_active(self.btns_rough_editor, r_ed)
        self.lbl_rough_editor_desc.setText(self.i18n.t(f"rough_editor_desc_{r_ed}"))
        self._set_seg_active(self.btns_ai_editor, r_ed)
        self.lbl_ai_editor_desc.setText(self.i18n.t(f"rough_editor_desc_{r_ed}"))

        # AI Edit
        agg = (
            self.settings.ai_edit_aggressiveness
            if self.settings.ai_edit_aggressiveness in ("light", "balanced", "strict")
            else "balanced"
        )
        self._set_seg_active(self.btns_ai_agg, agg)
        self.lbl_ai_agg_desc.setText(self.i18n.t(f"ai_agg_desc_{agg}"))

        out_m = (
            self.settings.ai_edit_output_mode
            if self.settings.ai_edit_output_mode in ("cut", "disable")
            else "cut"
        )
        self._set_seg_active(self.btns_ai_output_mode, out_m)
        self.lbl_ai_mode_desc.setText(self.i18n.t(f"ai_mode_desc_{out_m}"))
        act_code, _act_status_key, act_desc_key = resolve_ai_action_guard_state(
            has_video=self.current_video is not None,
            mic_track_no=self.mic_track_no,
            game_track_no=self.game_track_no,
        )
        self._set_seg_active(self.btns_ai_action_placeholder, act_code)
        self.lbl_ai_action_desc.setText(self.i18n.t(act_desc_key))

        # Shorts
        s_style = "montage" if self.settings.shorts_style == "montage" else "story"
        self._set_seg_active(self.btns_shorts_style, s_style)
        self.lbl_shorts_style_desc.setText(self.i18n.t(f"shorts_style_desc_{s_style}"))

        mid_mode = resolve_shorts_middle_card_mode(s_style)
        self.shorts_mid_stack.setCurrentIndex(1 if mid_mode == "game_profile" else 0)

        s_frame = (
            self.settings.framing_mode
            if self.settings.framing_mode in ("center", "podcast", "split_facecam")
            else "center"
        )
        self._set_seg_active(self.btns_shorts_framing, s_frame)
        self.lbl_shorts_framing_desc.setText(self.i18n.t(f"shorts_framing_desc_{s_frame}"))

        g_prof = normalize_montage_game_profile(self.settings.montage_game_profile)
        self._set_seg_active(self.btns_shorts_game_profile, g_prof)
        self.lbl_shorts_game_profile_desc.setText(
            self.i18n.t(f"shorts_game_profile_desc_{g_prof}")
        )

        s_out = (
            self.settings.shorts_output_mode
            if self.settings.shorts_output_mode
            in ("mp4_only", "mp4_davinci", "mp4_premiere", "davinci_only", "premiere_only")
            else "mp4_davinci"
        )
        self.combo_shorts_output.blockSignals(True)
        idx = self.combo_shorts_output.findData(s_out)
        if idx >= 0:
            self.combo_shorts_output.setCurrentIndex(idx)
        self.combo_shorts_output.blockSignals(False)
        out_desc_key = (
            "shorts_output_desc_xml"
            if s_out in ("davinci_only", "premiere_only")
            else "shorts_output_desc_mp4"
        )
        self.lbl_shorts_output_desc.setText(self.i18n.t(out_desc_key))

    def _has_valid_ai_edit_llm(self) -> bool:
        if not self.settings.shorts_wizard_completed:
            return False
        if self.settings.shorts_engine == "ollama":
            return True
        if self.settings.shorts_engine == "gemini":
            return bool(self.settings.resolved_gemini_key())
        return False

    def _ensure_ai_edit_llm_ready(self) -> bool:
        if self._has_valid_ai_edit_llm():
            return True

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(self.i18n.t("ai_edit_llm_required_title"))
        box.setText(self.i18n.t("ai_edit_llm_required_msg"))
        btn_wiz = box.addButton(
            self.i18n.t("ai_edit_btn_open_wizard"), QMessageBox.ButtonRole.AcceptRole
        )
        btn_set = box.addButton(
            self.i18n.t("ai_edit_btn_open_settings"), QMessageBox.ButtonRole.ActionRole
        )
        box.addButton(self.i18n.t("btn_cancel"), QMessageBox.ButtonRole.RejectRole)
        box.exec()

        clicked = box.clickedButton()
        if clicked is btn_wiz:
            wiz = ShortsWizardDialog(self.settings, self.i18n, parent=self)
            wiz.exec()
            self._refresh_bottom_info_line()
        elif clicked is btn_set:
            dlg = SettingsDialog(self.settings, self.i18n, parent=self)
            if dlg.exec() == QDialog.DialogCode.Accepted:
                self._retranslate_ui()
        else:
            return False

        return self._has_valid_ai_edit_llm()

    def _refresh_bottom_info_line(self) -> None:
        if self.active_mode == "rough_cut":
            ed_map = {
                "davinci": self.i18n.t("editor_short_davinci"),
                "premiere": self.i18n.t("editor_short_premiere"),
                "both": self.i18n.t("editor_short_both"),
            }
            prof_map = {
                "tight": self.i18n.t("profile_tight"),
                "balanced": self.i18n.t("profile_balanced"),
                "relaxed": self.i18n.t("profile_relaxed"),
            }
            self.lbl_bottom_info.setText(
                self.i18n.t(
                    "info_rough_cut",
                    editor=ed_map.get(self.settings.editor_format, "DaVinci"),
                    profile=prof_map.get(self.settings.cut_profile, ""),
                )
            )
        elif self.active_mode == "shorts":
            if self.settings.shorts_style == "montage":
                self.lbl_bottom_info.setText(self.i18n.t("info_shorts_montage"))
                return
            eng = self.settings.shorts_engine
            if eng == "ollama":
                eng_txt = self.i18n.t("engine_short_ollama", model=self.settings.ollama_model)
            elif eng == "gemini":
                eng_txt = self.i18n.t("engine_short_gemini")
            else:
                eng_txt = self.i18n.t("engine_short_fast")
            self.lbl_bottom_info.setText(self.i18n.t("info_shorts", engine=eng_txt))
        elif self.active_mode == "ai_edit":
            if not self._has_valid_ai_edit_llm():
                self.lbl_bottom_info.setText(self.i18n.t("info_ai_edit_needs_llm"))
                return
            ed_map = {
                "davinci": self.i18n.t("editor_short_davinci"),
                "premiere": self.i18n.t("editor_short_premiere"),
                "both": self.i18n.t("editor_short_both"),
            }
            eng = self.settings.shorts_engine
            if eng == "ollama":
                eng_txt = self.i18n.t("engine_short_ollama", model=self.settings.ollama_model)
            else:
                eng_txt = self.i18n.t("engine_short_gemini")
            agg = (
                self.settings.ai_edit_aggressiveness
                if self.settings.ai_edit_aggressiveness in ("light", "balanced", "strict")
                else "balanced"
            )
            out_m = (
                self.settings.ai_edit_output_mode
                if self.settings.ai_edit_output_mode in ("cut", "disable")
                else "cut"
            )
            self.lbl_bottom_info.setText(
                self.i18n.t(
                    "info_ai_edit",
                    editor=ed_map.get(self.settings.editor_format, "DaVinci"),
                    engine=eng_txt,
                    agg=self.i18n.t(f"ai_edit_agg_{agg}"),
                    mode=self.i18n.t(f"ai_edit_mode_{out_m}"),
                )
            )

    # ------------------------------------------------------------------
    # Video Loading & In-Place Audio Track Inspection
    # ------------------------------------------------------------------

    def _browse_video(self) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            self.i18n.t("dialog_select_video"),
            "",
            self.i18n.t("dialog_video_filter"),
        )
        if file_path:
            self._load_video_path(file_path)

    def _load_video_path(self, raw_path: str) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            return
        path = Path(raw_path).resolve()
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
            return

        self.current_video = path
        self.current_probe = {}
        self.current_tracks = []
        self.mic_track_no = None
        self.game_track_no = None
        self.secondary_speech_track_no = None

        size_mb = path.stat().st_size / (1024 * 1024)
        self.lbl_file_name.setText(path.name)
        self.lbl_file_duration.setText(_format_file_size(size_mb))
        self.lbl_thumb.setPixmap(QPixmap())
        self.lbl_thumb.setText("▶")

        self.lbl_audio_strip_value.setText(self.i18n.t("probing_tracks"))
        self.btn_track_summary.setEnabled(False)
        self._apply_mode_visuals()

        self.drop_zone.set_has_file(True)
        self.center_stack.setCurrentIndex(1)
        self.bottom_stack.setCurrentIndex(0)

        self._inspect_worker = MediaInspectWorker(path)
        self._inspect_worker.inspected.connect(self._on_media_inspected)
        self._inspect_worker.failed.connect(self._on_inspect_failed)
        self._inspect_worker.start()

    def _on_media_inspected(
        self,
        video_str: str,
        probe: dict[str, Any],
        tracks_info: dict[str, Any],
        thumb_path: str,
    ) -> None:
        if self.current_video is None or str(self.current_video) != video_str:
            return

        self.current_probe = probe
        self.current_tracks = tracks_info.get("kanallar", [])
        self.mic_track_no = int(tracks_info.get("mikrofon_kanal_no", 1))
        self.game_track_no = int(tracks_info.get("oyun_kanal_no", 1))
        self.secondary_speech_track_no = tracks_info.get("onerilen_ikincil_kanal_no")

        v_info = probe.get("video", {})
        dur_str = format_hh_mm_ss(float(v_info.get("sure_sn", 0.0)))
        size_str = _format_file_size(float(v_info.get("dosya_boyutu_mb", 0.0)))
        res_str = v_info.get("cozunurluk") or ""
        self.lbl_file_duration.setText(f"{dur_str}  ·  {res_str}  ·  {size_str}")

        if thumb_path and Path(thumb_path).is_file():
            pix = QPixmap(thumb_path)
            if not pix.isNull():
                scaled = pix.scaled(
                    self.lbl_thumb.size(),
                    Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self.lbl_thumb.setPixmap(scaled)

        self.btn_track_summary.setEnabled(len(self.current_tracks) >= 1)
        self._refresh_track_pill_text()
        self._refresh_all_param_cards()

    def _on_inspect_failed(self, err: str) -> None:
        self.lbl_audio_strip_value.setText(self.i18n.t("audio_strip_single"))
        self.btn_track_summary.setEnabled(False)
        self._refresh_all_param_cards()

    def _refresh_track_pill_text(self) -> None:
        if self.current_video is None:
            self.lbl_audio_strip_value.setText("")
            return
        if not self.current_tracks:
            self.lbl_audio_strip_value.setText(self.i18n.t("probing_tracks"))
            return
        if len(self.current_tracks) == 1:
            self.lbl_audio_strip_value.setText(self.i18n.t("audio_strip_single"))
        elif self.secondary_speech_track_no is not None:
            self.lbl_audio_strip_value.setText(
                self.i18n.t(
                    "audio_strip_three",
                    mic=self.mic_track_no or 1,
                    game=self.game_track_no or 1,
                    secondary=self.secondary_speech_track_no,
                )
            )
        else:
            self.lbl_audio_strip_value.setText(
                self.i18n.t(
                    "audio_strip_two",
                    mic=self.mic_track_no or 1,
                    game=self.game_track_no or 1,
                )
            )

    def _open_track_picker(self) -> None:
        if len(self.current_tracks) < 1:
            return
        dlg = TrackPickerDialog(
            tracks=self.current_tracks,
            current_game_no=self.game_track_no or 1,
            current_mic_no=self.mic_track_no or 1,
            current_secondary_no=self.secondary_speech_track_no,
            i18n=self.i18n,
            parent=self,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.game_track_no = dlg.selected_game
            self.mic_track_no = dlg.selected_mic
            self.secondary_speech_track_no = dlg.selected_secondary
            self._refresh_track_pill_text()
            self._refresh_all_param_cards()
            if self.bottom_stack.currentIndex() == 2:
                self.bottom_stack.setCurrentIndex(0)

    def _set_rough_profile(self, code: str) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            return
        if code not in ("tight", "balanced", "relaxed"):
            return
        if code != self.settings.cut_profile:
            self.settings.cut_profile = code
            self.settings.save()
        self._refresh_all_param_cards()
        self._refresh_bottom_info_line()
        if self.bottom_stack.currentIndex() == 2:
            self.bottom_stack.setCurrentIndex(0)

    def _set_editor_format(self, code: str) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            return
        if code not in ("davinci", "premiere", "both"):
            return
        normalized = normalize_editor_format(code)
        if normalized != normalize_editor_format(self.settings.editor_format):
            self.settings.editor_format = normalized
            self.settings.save()
        self._refresh_all_param_cards()
        self._refresh_bottom_info_line()
        if self.bottom_stack.currentIndex() == 2:
            self.bottom_stack.setCurrentIndex(0)

    def _set_rough_editor(self, code: str) -> None:
        self._set_editor_format(code)

    def _set_shorts_style(self, code: str) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            return
        if code not in ("story", "montage"):
            return
        if code != self.settings.shorts_style:
            self.settings.shorts_style = code
            self.settings.save()
        self._refresh_all_param_cards()
        self._refresh_bottom_info_line()
        if self.bottom_stack.currentIndex() == 2:
            self.bottom_stack.setCurrentIndex(0)

    def _set_shorts_framing(self, code: str) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            return
        if code not in ("center", "podcast", "split_facecam"):
            return
        if code != self.settings.framing_mode:
            self.settings.framing_mode = code
            self.settings.save()
        self._refresh_all_param_cards()
        if self.bottom_stack.currentIndex() == 2:
            self.bottom_stack.setCurrentIndex(0)

    def _set_montage_game_profile(self, code: str) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            return
        if code not in ("generic", "war_thunder"):
            return
        normalized = normalize_montage_game_profile(code)
        if normalized != normalize_montage_game_profile(self.settings.montage_game_profile):
            self.settings.montage_game_profile = normalized
            self.settings.save()
        self._refresh_all_param_cards()
        self._refresh_bottom_info_line()
        if self.bottom_stack.currentIndex() == 2:
            self.bottom_stack.setCurrentIndex(0)

    def _on_shorts_output_changed(self, _index: int) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            return
        code = self.combo_shorts_output.currentData()
        if code not in (
            "mp4_only",
            "mp4_davinci",
            "mp4_premiere",
            "davinci_only",
            "premiere_only",
        ):
            return
        if code != self.settings.shorts_output_mode:
            self.settings.shorts_output_mode = code
            self.settings.save()
        self._refresh_all_param_cards()
        self._refresh_bottom_info_line()
        if self.bottom_stack.currentIndex() == 2:
            self.bottom_stack.setCurrentIndex(0)

    def _set_ai_agg(self, code: str) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            return
        if code not in ("light", "balanced", "strict"):
            return
        if code != self.settings.ai_edit_aggressiveness:
            self.settings.ai_edit_aggressiveness = code
            self.settings.save()
        self._refresh_all_param_cards()
        self._refresh_bottom_info_line()
        if self.bottom_stack.currentIndex() == 2:
            self.bottom_stack.setCurrentIndex(0)

    def _set_ai_output_mode(self, code: str) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            return
        if code not in ("cut", "disable"):
            return
        if code != self.settings.ai_edit_output_mode:
            self.settings.ai_edit_output_mode = code
            self.settings.save()
        self._refresh_all_param_cards()
        self._refresh_bottom_info_line()
        if self.bottom_stack.currentIndex() == 2:
            self.bottom_stack.setCurrentIndex(0)

    def _clear_video(self) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            return
        self.current_video = None
        self.current_probe = {}
        self.current_tracks = []
        self.mic_track_no = None
        self.game_track_no = None
        self.secondary_speech_track_no = None
        self.drop_zone.set_has_file(False)
        self.center_stack.setCurrentIndex(0)
        self.bottom_stack.setCurrentIndex(0)
        self._refresh_all_param_cards()

    # ------------------------------------------------------------------
    # Settings & Execution
    # ------------------------------------------------------------------

    def _open_settings(self) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            return
        dlg = SettingsDialog(self.settings, self.i18n, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._retranslate_ui()
            if self.bottom_stack.currentIndex() == 2:
                self.bottom_stack.setCurrentIndex(0)

    def _start_processing(self) -> None:
        if self.current_video is None or not self.current_video.is_file():
            QMessageBox.warning(
                self,
                self.i18n.t("error_title"),
                self.i18n.t("error_no_video"),
            )
            return

        if self.active_mode == "shorts" and self.settings.shorts_engine == "gemini":
            if not self.settings.resolved_gemini_key():
                wiz = ShortsWizardDialog(self.settings, self.i18n, parent=self)
                if wiz.exec() != QDialog.DialogCode.Accepted:
                    return
                self._refresh_bottom_info_line()

        if self.active_mode == "ai_edit":
            if not self._ensure_ai_edit_llm_ready():
                return

        self._is_cancelling = False
        self.btn_cancel.setEnabled(True)
        self.progress_bar.setValue(2)
        self.lbl_progress_status.setText(self.i18n.t("status_extracting_audio"))
        self.bottom_stack.setCurrentIndex(1)
        self._set_controls_locked(True)

        self._proc_worker = ProcessingWorker(
            mode=self.active_mode,
            video_path=self.current_video,
            settings=self.settings,
            txt_labels=self.i18n.txt_labels(),
            mic_track=self.mic_track_no,
            game_track=self.game_track_no,
            secondary_speech_track=self.secondary_speech_track_no,
            edit_note=self.edit_ai_note.text().strip() if self.active_mode == "ai_edit" else "",
            gemini_error_labels=self.i18n.gemini_error_labels(),
        )
        self._proc_worker.progress.connect(self._on_worker_progress)
        self._proc_worker.completed.connect(self._on_worker_completed)
        self._proc_worker.cancelled.connect(self._on_worker_cancelled)
        self._proc_worker.failed.connect(self._on_worker_failed)
        self._proc_worker.start()

    def _cancel_processing(self) -> None:
        if self._is_cancelling:
            return
        self._is_cancelling = True
        self.btn_cancel.setEnabled(False)
        self.lbl_progress_status.setText(self.i18n.t("status_cancelling"))
        if self._proc_worker is not None and self._proc_worker.isRunning():
            self._proc_worker.request_cancel()

    def _on_worker_cancelled(self, stage: str) -> None:
        self._is_cancelling = False
        self.btn_cancel.setEnabled(True)
        self._set_controls_locked(False)
        self.progress_bar.setValue(0)
        self.bottom_stack.setCurrentIndex(0)
        self.lbl_bottom_info.setText(self.i18n.t("status_cancelled"))

    def _set_controls_locked(self, locked: bool) -> None:
        self.btn_mode_rough.setEnabled(not locked)
        self.btn_mode_ai_edit.setEnabled(not locked)
        self.btn_mode_shorts.setEnabled(not locked)
        self.btn_lang_badge.setEnabled(not locked)
        self.btn_ai_status.setEnabled(not locked)
        self.btn_settings.setEnabled(not locked)
        self.btn_remove_file.setEnabled(not locked)
        self.btn_track_summary.setEnabled((not locked) and len(self.current_tracks) >= 1)
        self.param_stack.setEnabled(not locked)
        self.box_ai_action_placeholder.setEnabled(False)

    def _on_worker_progress(self, pct: int, status_key: str, params: dict[str, Any]) -> None:
        if self._is_cancelling:
            return
        self.progress_bar.setValue(max(0, min(100, pct)))
        msg = self.i18n.t(status_key, **params)
        self.lbl_progress_status.setText(f"{msg}  ({pct}%)")

    def _on_worker_completed(self, mode: str, result: dict[str, Any]) -> None:
        self._is_cancelling = False
        self.btn_cancel.setEnabled(True)
        self._set_controls_locked(False)
        self.last_output_dir = Path(result.get("output_dir", str(self.settings.resolved_output_dir())))

        if mode == "rough_cut":
            self.lbl_done_summary.setText(
                self.i18n.t(
                    "done_rough_cut",
                    clips=result["clips"],
                    raw_min=result["raw_min"],
                    cut_min=result["cut_min"],
                    saved=result["saved"],
                )
            )
        elif mode == "shorts":
            count = int(result.get("count", 0))
            if count <= 0:
                self.lbl_done_summary.setText(self.i18n.t("done_shorts_empty"))
            else:
                mp4_c = int(result.get("mp4_count", 0))
                xml_c = int(result.get("xml_count", 0))
                txt_c = int(result.get("txt_count", 0))
                files = list(result.get("files") or [])
                parts: list[str] = []
                if mp4_c > 0:
                    parts.append(f"{mp4_c} MP4")
                if xml_c > 0:
                    ext_tags = []
                    if any(str(f).endswith(".fcpxml") for f in files):
                        ext_tags.append(".fcpxml")
                    if any(str(f).endswith(".xml") for f in files):
                        ext_tags.append(".xml")
                    ext_str = "/".join(ext_tags) if ext_tags else "XML"
                    parts.append(f"{xml_c} {ext_str}")
                if txt_c > 0:
                    parts.append(f"{txt_c} .txt")
                if parts:
                    summary = " · ".join(parts)
                    if files:
                        preview = ", ".join(str(f) for f in files[:3])
                        if len(files) > 3:
                            preview += f" (+{len(files) - 3})"
                        summary = f"{summary} ({preview})"
                    self.lbl_done_summary.setText(
                        self.i18n.t("done_shorts_files", summary=summary)
                    )
                else:
                    self.lbl_done_summary.setText(self.i18n.t("done_shorts", count=count))

            if result.get("ai_fallback_reason"):
                cur_txt = self.lbl_done_summary.text()
                self.lbl_done_summary.setText(
                    f"{cur_txt}\n{self.i18n.t('shorts_ai_fallback_notice')}"
                )
        elif mode == "ai_edit":
            summary = self.i18n.t(
                "done_ai_edit",
                raw_min=result["raw_min"],
                cut_min=result["cut_min"],
                dropped=result["dropped_blocks"],
                win_ok=result["windows_processed"],
                win_total=result["windows_total"],
            )
            failsafe = int(result.get("windows_kept_failsafe", 0))
            if failsafe > 0:
                summary += "\n" + self.i18n.t(
                    "done_ai_edit_failsafe_notice", failsafe=failsafe
                )
            self.lbl_done_summary.setText(summary)

        self.bottom_stack.setCurrentIndex(2)

    def _on_worker_failed(self, err_msg: str) -> None:
        self._is_cancelling = False
        self.btn_cancel.setEnabled(True)
        self._set_controls_locked(False)
        self.bottom_stack.setCurrentIndex(0)
        QMessageBox.critical(self, self.i18n.t("error_title"), err_msg)

    def closeEvent(self, event) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            self._proc_worker.request_cancel()
            self._proc_worker.wait(2500)
        super().closeEvent(event)

    def _open_output_folder(self) -> None:
        target = self.last_output_dir
        target.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(target))
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))


def _install_exception_hooks(app: QApplication, i18n: I18n) -> None:
    """Log unhandled main-thread and background-thread exceptions so pythonw.exe never crashes silently."""
    def _handle_main_exception(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        append_crash_log("main_thread", tb_text)
        try:
            if QApplication.instance() is not None:
                QMessageBox.critical(
                    None,
                    i18n.t("error_title"),
                    i18n.t("error_unexpected_crash", log_path=str(DIAG_LOG_PATH)),
                )
        except Exception:
            pass

    def _handle_thread_exception(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is not None and issubclass(args.exc_type, SystemExit):
            return
        tb_text = "".join(
            traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)
        )
        t_name = args.thread.name if args.thread is not None else "unknown"
        append_crash_log(f"thread:{t_name}", tb_text)

    sys.excepthook = _handle_main_exception
    threading.excepthook = _handle_thread_exception


def main() -> int:
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "Ozi2635.KlipTakt.Desktop.1.3"
            )
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName("KlipTakt")
    if APP_ICON_PATH.is_file():
        app.setWindowIcon(QIcon(str(APP_ICON_PATH)))
    app.setStyleSheet(DARK_GLASS_QSS)
    win = KlipTaktWindow()
    _install_exception_hooks(app, win.i18n)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
