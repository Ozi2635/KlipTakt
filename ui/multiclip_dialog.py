"""Dark-glass Multi-Clip Vlog Ordering & Timeline Format modal dialog."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from core import SUPPORTED_VIDEO_EXTENSIONS
from core.media_info import (
    ClipMeta,
    probe_clip_metadata,
    sanitize_project_name,
    sort_clips_by_creation_time,
    sort_clips_by_filename,
    suggest_multiclip_project_name,
)
from core.transcriber import format_hh_mm_ss
from ui import (
    APP_ICON_PATH,
    I18n,
    UserSettings,
    resolve_multiclip_timeline_format,
)

STANDARD_RESOLUTIONS: tuple[tuple[int, int], ...] = (
    (1920, 1080),
    (2560, 1440),
    (3840, 2160),
    (1080, 1920),
)
STANDARD_FPS: tuple[float, ...] = (24.0, 25.0, 30.0, 50.0, 60.0)


def _format_fps_label(fps_val: float) -> str:
    if abs(fps_val - round(fps_val)) <= 0.02:
        return f"{int(round(fps_val))} fps"
    return f"{fps_val:.2f} fps"


class _AddClipsProbeThread(QThread):
    probed = Signal(list)

    def __init__(self, paths: list[Path]) -> None:
        super().__init__()
        self.paths = paths

    def run(self) -> None:
        metas: list[ClipMeta] = []
        for p in self.paths:
            try:
                metas.append(probe_clip_metadata(p))
            except Exception:
                continue
        self.probed.emit(metas)


class MultiClipOrderDialog(QDialog):
    """Modal dialog for reviewing/reordering vlog clips and choosing sequence resolution & FPS."""

    def __init__(
        self,
        clips: list[ClipMeta],
        timeline_width: int,
        timeline_height: int,
        timeline_fps: float,
        user_customized_format: bool,
        settings: UserSettings,
        i18n: I18n,
        project_name: str = "",
        user_customized_name: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings
        self.i18n = i18n
        self.clips: list[ClipMeta] = list(clips)
        self.timeline_width = int(timeline_width)
        self.timeline_height = int(timeline_height)
        self.timeline_fps = float(timeline_fps)
        self.user_customized_format = bool(user_customized_format)
        suggested = suggest_multiclip_project_name([c.path for c in self.clips])
        self.project_name = sanitize_project_name(project_name, fallback=suggested) if (project_name or "").strip() else suggested
        self.user_customized_name = bool(user_customized_name)
        self._add_thread: _AddClipsProbeThread | None = None

        self.setWindowTitle(self.i18n.t("multiclip_dialog_title"))
        if APP_ICON_PATH.is_file():
            self.setWindowIcon(QIcon(str(APP_ICON_PATH)))
        self.setMinimumSize(760, 540)
        self.resize(840, 600)
        self.setModal(True)

        self._build_ui()
        self._rebuild_format_combos()
        self._rebuild_clip_rows()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        # ---- 1. First-use info banner with bottom-left "Don't show again" checkbox ----
        self.tip_banner = QFrame()
        self.tip_banner.setObjectName("GlassCard")
        self.tip_banner.setStyleSheet(
            "QFrame#GlassCard { background-color: rgba(14, 165, 233, 0.10); "
            "border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 12px; }"
        )
        tip_lay = QVBoxLayout(self.tip_banner)
        tip_lay.setContentsMargins(14, 11, 14, 10)
        tip_lay.setSpacing(8)

        lbl_tip = QLabel(self.i18n.t("multiclip_order_tip_text"))
        lbl_tip.setWordWrap(True)
        lbl_tip.setStyleSheet("color: #E0F2FE; font-size: 12.5px;")
        tip_lay.addWidget(lbl_tip)

        tip_bottom = QHBoxLayout()
        tip_bottom.setContentsMargins(0, 0, 0, 0)
        self.chk_hide_tip = QCheckBox(self.i18n.t("multiclip_hide_tip_checkbox"))
        self.chk_hide_tip.setChecked(bool(self.settings.hide_multiclip_order_tip))
        self.chk_hide_tip.setStyleSheet("color: #94A3B8; font-size: 11.5px;")
        self.chk_hide_tip.toggled.connect(self._on_hide_tip_toggled)
        tip_bottom.addWidget(self.chk_hide_tip)
        tip_bottom.addStretch(1)
        tip_lay.addLayout(tip_bottom)

        self.tip_banner.setVisible(not bool(self.settings.hide_multiclip_order_tip))
        root.addWidget(self.tip_banner)

        # ---- 2. Project Name & Timeline Format Bar (User Controlled) ----
        fmt_card = QFrame()
        fmt_card.setObjectName("ParamCard")
        fmt_lay = QVBoxLayout(fmt_card)
        fmt_lay.setContentsMargins(14, 12, 14, 12)
        fmt_lay.setSpacing(10)

        name_row = QHBoxLayout()
        name_row.setSpacing(10)

        lbl_proj = QLabel(self.i18n.t("multiclip_lbl_project_name"))
        lbl_proj.setStyleSheet("color: #CBD5E1; font-weight: 600;")
        name_row.addWidget(lbl_proj)

        self.edit_project_name = QLineEdit(self.project_name)
        self.edit_project_name.setPlaceholderText(
            self.i18n.t("multiclip_project_name_placeholder")
        )
        self.edit_project_name.textEdited.connect(self._on_project_name_edited)
        name_row.addWidget(self.edit_project_name, 1)
        fmt_lay.addLayout(name_row)

        fmt_row = QHBoxLayout()
        fmt_row.setSpacing(12)

        lbl_res = QLabel(self.i18n.t("multiclip_lbl_resolution"))
        lbl_res.setStyleSheet("color: #CBD5E1; font-weight: 600;")
        fmt_row.addWidget(lbl_res)

        self.combo_res = QComboBox()
        self.combo_res.setMinimumWidth(145)
        self.combo_res.currentIndexChanged.connect(self._on_user_format_changed)
        fmt_row.addWidget(self.combo_res)

        lbl_fps = QLabel(self.i18n.t("multiclip_lbl_fps"))
        lbl_fps.setStyleSheet("color: #CBD5E1; font-weight: 600;")
        fmt_row.addWidget(lbl_fps)

        self.combo_fps = QComboBox()
        self.combo_fps.setMinimumWidth(115)
        self.combo_fps.currentIndexChanged.connect(self._on_user_format_changed)
        fmt_row.addWidget(self.combo_fps)

        fmt_row.addStretch(1)

        self.lbl_mixed_badge = QLabel(self.i18n.t("multiclip_mixed_format_badge"))
        self.lbl_mixed_badge.setObjectName("SoonBadge")
        self.lbl_mixed_badge.setVisible(False)
        fmt_row.addWidget(self.lbl_mixed_badge)

        fmt_lay.addLayout(fmt_row)
        root.addWidget(fmt_card)

        # ---- 3. Sort & Add Toolbar ----
        tools_row = QHBoxLayout()
        tools_row.setSpacing(8)

        self.btn_sort_time = QPushButton(self.i18n.t("multiclip_btn_sort_time"))
        self.btn_sort_time.setObjectName("SecondaryBtn")
        self.btn_sort_time.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_sort_time.clicked.connect(self._on_sort_by_time)
        tools_row.addWidget(self.btn_sort_time)

        self.btn_sort_name = QPushButton(self.i18n.t("multiclip_btn_sort_name"))
        self.btn_sort_name.setObjectName("SecondaryBtn")
        self.btn_sort_name.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_sort_name.clicked.connect(self._on_sort_by_name)
        tools_row.addWidget(self.btn_sort_name)

        tools_row.addStretch(1)

        self.btn_add_clips = QPushButton(self.i18n.t("multiclip_btn_add_clips"))
        self.btn_add_clips.setObjectName("AccentBtn")
        self.btn_add_clips.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_add_clips.clicked.connect(self._on_add_clips)
        tools_row.addWidget(self.btn_add_clips)

        root.addLayout(tools_row)

        # ---- 4. Scrollable Clip List ----
        self.scroll = QScrollArea()
        self.scroll.setObjectName("HudScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)

        self.list_container = QWidget()
        self.list_container.setStyleSheet("background: transparent;")
        self.list_layout = QVBoxLayout(self.list_container)
        self.list_layout.setContentsMargins(0, 2, 4, 2)
        self.list_layout.setSpacing(6)
        self.scroll.setWidget(self.list_container)
        root.addWidget(self.scroll, 1)

        # ---- 5. Footer Buttons ----
        footer = QHBoxLayout()
        self.lbl_summary = QLabel("")
        self.lbl_summary.setStyleSheet("color: #94A3B8; font-size: 12px;")
        footer.addWidget(self.lbl_summary)
        footer.addStretch(1)

        btn_cancel = QPushButton(self.i18n.t("btn_cancel"))
        btn_cancel.setObjectName("SecondaryBtn")
        btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_cancel.clicked.connect(self.reject)
        footer.addWidget(btn_cancel)

        self.btn_confirm = QPushButton(self.i18n.t("multiclip_btn_confirm"))
        self.btn_confirm.setObjectName("PrimaryStartBtn")
        self.btn_confirm.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_confirm.clicked.connect(self._on_confirm)
        footer.addWidget(self.btn_confirm)

        root.addLayout(footer)

    def _on_hide_tip_toggled(self, checked: bool) -> None:
        self.settings.hide_multiclip_order_tip = bool(checked)
        self.settings.save()

    def _on_project_name_edited(self, text: str) -> None:
        self.user_customized_name = True
        self.project_name = text

    def _sync_default_project_name(self) -> None:
        if self.user_customized_name:
            return
        suggested = suggest_multiclip_project_name([c.path for c in self.clips])
        self.project_name = suggested
        self.edit_project_name.blockSignals(True)
        self.edit_project_name.setText(suggested)
        self.edit_project_name.blockSignals(False)

    def _sync_default_format_from_first_clip(self) -> None:
        w, h, fps = resolve_multiclip_timeline_format(
            clips=self.clips,
            current_width=self.timeline_width,
            current_height=self.timeline_height,
            current_fps=self.timeline_fps,
            user_customized=self.user_customized_format,
        )
        self.timeline_width = w
        self.timeline_height = h
        self.timeline_fps = fps

    def _rebuild_format_combos(self) -> None:
        self._sync_default_format_from_first_clip()

        # Resolution choices: current + 1st clip + unique source resolutions + standard presets
        res_choices: list[tuple[int, int]] = []
        candidates_res: list[tuple[int, int]] = [(self.timeline_width, self.timeline_height)]
        for c in self.clips:
            candidates_res.append((c.width, c.height))
        candidates_res.extend(STANDARD_RESOLUTIONS)
        for pair in candidates_res:
            if pair[0] > 0 and pair[1] > 0 and pair not in res_choices:
                res_choices.append(pair)

        # FPS choices: current + 1st clip + unique source FPS + standard presets
        fps_choices: list[float] = []
        candidates_fps: list[float] = [self.timeline_fps]
        for c in self.clips:
            candidates_fps.append(c.fps)
        candidates_fps.extend(STANDARD_FPS)
        for fv in candidates_fps:
            if fv > 0 and not any(abs(fv - ex) <= 0.02 for ex in fps_choices):
                fps_choices.append(fv)

        self.combo_res.blockSignals(True)
        self.combo_res.clear()
        for w, h in res_choices:
            self.combo_res.addItem(f"{w}×{h}", (w, h))
        idx_r = next(
            (
                i
                for i in range(self.combo_res.count())
                if self.combo_res.itemData(i) == (self.timeline_width, self.timeline_height)
            ),
            0,
        )
        self.combo_res.setCurrentIndex(idx_r)
        self.combo_res.blockSignals(False)

        self.combo_fps.blockSignals(True)
        self.combo_fps.clear()
        for fv in fps_choices:
            self.combo_fps.addItem(_format_fps_label(fv), fv)
        idx_f = next(
            (i for i in range(self.combo_fps.count()) if abs(float(self.combo_fps.itemData(i)) - self.timeline_fps) <= 0.02),
            0,
        )
        self.combo_fps.setCurrentIndex(idx_f)
        self.combo_fps.blockSignals(False)

        unique_res = {(c.width, c.height) for c in self.clips}
        unique_fps = {round(c.fps, 2) for c in self.clips}
        is_mixed = len(unique_res) > 1 or len(unique_fps) > 1
        self.lbl_mixed_badge.setVisible(is_mixed)

    def _on_user_format_changed(self) -> None:
        res_data = self.combo_res.currentData()
        fps_data = self.combo_fps.currentData()
        if isinstance(res_data, tuple) and len(res_data) == 2:
            self.timeline_width, self.timeline_height = int(res_data[0]), int(res_data[1])
        if fps_data is not None:
            self.timeline_fps = float(fps_data)
        self.user_customized_format = True

    def _rebuild_clip_rows(self) -> None:
        while self.list_layout.count():
            item = self.list_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        total_dur = sum(c.duration_sec for c in self.clips)
        self.lbl_summary.setText(
            self.i18n.t(
                "multiclip_dialog_summary_fmt",
                count=len(self.clips),
                duration=format_hh_mm_ss(total_dur),
            )
        )
        self.btn_confirm.setEnabled(len(self.clips) >= 1)

        for idx, clip in enumerate(self.clips):
            row_frame = QFrame()
            row_frame.setObjectName("MiniParamBox")
            rl = QHBoxLayout(row_frame)
            rl.setContentsMargins(12, 8, 10, 8)
            rl.setSpacing(10)

            lbl_num = QLabel(f"#{idx + 1}")
            lbl_num.setFixedWidth(30)
            lbl_num.setStyleSheet("color: #38BDF8; font-weight: 700; font-size: 12.5px;")
            rl.addWidget(lbl_num)

            info_col = QVBoxLayout()
            info_col.setSpacing(2)
            lbl_name = QLabel(clip.filename)
            lbl_name.setStyleSheet("color: #F1F5F9; font-weight: 600; font-size: 12.5px;")
            info_col.addWidget(lbl_name)

            ts_local = clip.creation_time.astimezone().strftime("%Y-%m-%d %H:%M:%S")
            meta_txt = (
                f"{format_hh_mm_ss(clip.duration_sec)}  ·  "
                f"{clip.width}×{clip.height}  ·  "
                f"{_format_fps_label(clip.fps)}  ·  "
                f"{ts_local}"
            )
            lbl_meta = QLabel(meta_txt)
            lbl_meta.setStyleSheet("color: #94A3B8; font-size: 11px;")
            info_col.addWidget(lbl_meta)
            rl.addLayout(info_col, 1)

            btn_up = QPushButton("↑")
            btn_up.setObjectName("SecondaryBtn")
            btn_up.setFixedSize(30, 28)
            btn_up.setStyleSheet("padding: 0px;")
            btn_up.setEnabled(idx > 0)
            btn_up.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_up.clicked.connect(lambda _=False, i=idx: self._move_clip(i, -1))
            rl.addWidget(btn_up)

            btn_down = QPushButton("↓")
            btn_down.setObjectName("SecondaryBtn")
            btn_down.setFixedSize(30, 28)
            btn_down.setStyleSheet("padding: 0px;")
            btn_down.setEnabled(idx < len(self.clips) - 1)
            btn_down.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_down.clicked.connect(lambda _=False, i=idx: self._move_clip(i, +1))
            rl.addWidget(btn_down)

            btn_del = QPushButton("×")
            btn_del.setObjectName("RemoveFileBtn")
            btn_del.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_del.clicked.connect(lambda _=False, i=idx: self._remove_clip(i))
            rl.addWidget(btn_del)

            self.list_layout.addWidget(row_frame)

        self.list_layout.addStretch(1)

    def _move_clip(self, index: int, delta: int) -> None:
        target = index + delta
        if not (0 <= index < len(self.clips) and 0 <= target < len(self.clips)):
            return
        self.clips[index], self.clips[target] = self.clips[target], self.clips[index]
        self._rebuild_format_combos()
        self._rebuild_clip_rows()

    def _remove_clip(self, index: int) -> None:
        if 0 <= index < len(self.clips):
            self.clips.pop(index)
            self._sync_default_project_name()
            self._rebuild_format_combos()
            self._rebuild_clip_rows()

    def _on_sort_by_time(self) -> None:
        self.clips = sort_clips_by_creation_time(self.clips)
        self._rebuild_format_combos()
        self._rebuild_clip_rows()

    def _on_sort_by_name(self) -> None:
        self.clips = sort_clips_by_filename(self.clips)
        self._rebuild_format_combos()
        self._rebuild_clip_rows()

    def _on_add_clips(self) -> None:
        if self._add_thread is not None and self._add_thread.isRunning():
            return
        files, _ = QFileDialog.getOpenFileNames(
            self,
            self.i18n.t("dialog_select_videos_multi"),
            "",
            self.i18n.t("dialog_video_filter"),
        )
        valid = [
            Path(f).resolve()
            for f in files
            if Path(f).is_file() and Path(f).suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
        ]
        if not valid:
            return
        self.btn_add_clips.setEnabled(False)
        self._add_thread = _AddClipsProbeThread(valid)
        self._add_thread.probed.connect(self._on_added_clips_probed)
        self._add_thread.start()

    def _on_added_clips_probed(self, new_metas: list[Any]) -> None:
        self.btn_add_clips.setEnabled(True)
        existing = {str(c.path) for c in self.clips}
        for cm in new_metas:
            if str(cm.path) not in existing:
                self.clips.append(cm)
                existing.add(str(cm.path))
        self._sync_default_project_name()
        self._rebuild_format_combos()
        self._rebuild_clip_rows()

    def _on_confirm(self) -> None:
        fallback = suggest_multiclip_project_name([c.path for c in self.clips])
        self.project_name = sanitize_project_name(
            self.edit_project_name.text(), fallback=fallback
        )
        self.settings.hide_multiclip_order_tip = bool(self.chk_hide_tip.isChecked())
        self.settings.save()
        self.accept()

    def done(self, result: int) -> None:
        if self._add_thread is not None and self._add_thread.isRunning():
            self._add_thread.wait(1500)
        super().done(result)
