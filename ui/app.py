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
import tempfile
from typing import Any

# Ensure project root is on sys.path when launched via 'pythonw.exe ui\app.py'
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QDragEnterEvent, QDropEvent, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core import CACHE_DIR, SUPPORTED_VIDEO_EXTENSIONS
from core.cancellation import (
    OperationCancelled,
    ProcessController,
    check_cancelled,
    set_active_controller,
)
from core.audio_analyzer import (
    analyze_action_peaks,
    detect_audio_tracks,
    extract_thumbnail,
    probe_media,
)
from core.rough_cut import analyze_video_for_rough_cut, build_rough_cut_plan
from core.shorts_ai import (
    SelectedShortClip,
    select_clips_fast_no_ai,
    select_clips_gemini,
    select_clips_ollama,
)
from core.shorts_montage import (
    build_montage_nle_plan,
    build_montage_sequences,
    build_short_nle_plan,
)
from core.shorts_render import (
    render_montage_video,
    render_short_video,
    save_short_metadata_txt,
)
from core.smart_reframe import (
    compute_hybrid_split_shots,
    compute_reframe_shots,
    recommended_subtitle_margin_v,
)
from core.subtitle_gen import generate_ass_subtitles
from core.transcriber import (
    TranscriptResult,
    build_transcript_cache_path,
    extract_16k_mono_wav,
    format_hh_mm_ss,
    load_wav_as_numpy,
    transcribe_in_subprocess,
)
from exporters.davinci_fcpxml import export_davinci_fcpxml
from exporters.premiere_xml import export_premiere_xml
from ui import DARK_GLASS_QSS, I18n, UserSettings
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
    """Background QThread running either Rough Cut export or 3-engine Shorts generation."""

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
    ) -> None:
        super().__init__()
        self.mode = mode
        self.video_path = video_path
        self.settings = settings
        self.txt_labels = txt_labels
        self.mic_track = mic_track
        self.game_track = game_track
        self.controller = ProcessController()

    def request_cancel(self) -> None:
        self.controller.cancel()

    def run(self) -> None:
        set_active_controller(self.controller)
        try:
            self.controller.check_cancelled(self.mode)
            if self.mode == "rough_cut":
                self._run_rough_cut()
            else:
                self._run_shorts()
        except OperationCancelled as exc:
            self.controller.cleanup_artifacts()
            self.controller.log_cancelled(exc.stage)
            self.cancelled.emit(exc.stage)
        except Exception as exc:
            if self.controller.is_cancelled:
                self.controller.cleanup_artifacts()
                self.controller.log_cancelled()
                self.cancelled.emit(self.controller.cancelled_stage)
            else:
                self.failed.emit(str(exc))
        finally:
            set_active_controller(None)

    def _run_rough_cut(self) -> None:
        out_dir = self.settings.resolved_output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)

        def _on_stage(ratio: float, stage_key: str) -> None:
            status_map = {
                "extracting_audio": "status_extracting_audio",
                "analyzing_peaks": "status_analyzing_peaks",
                "transcribing": "status_transcribing",
                "cache_hit": "status_cache_hit",
            }
            self.progress.emit(
                int(round(ratio * 78)),
                status_map.get(stage_key, "status_transcribing"),
                {},
            )

        _, analysis_data = analyze_video_for_rough_cut(
            video_path=self.video_path,
            mic_track=self.mic_track,
            game_track=self.game_track,
            language=self.settings.speech_lang,
            model_name="large-v3",
            device=self.settings.hardware,
            initial_prompt=self.settings.initial_prompt,
            use_cache=True,
            progress_callback=_on_stage,
        )

        self.progress.emit(82, "status_planning", {})
        custom_params: dict[str, float] | None = None
        if self.settings.use_custom_cut:
            custom_params = {
                "pad_start": self.settings.custom_pad_start,
                "pad_end": self.settings.custom_pad_end,
                "max_silence": self.settings.custom_max_silence,
                "merge_gap": self.settings.custom_merge_gap,
                "action_pre": self.settings.custom_action_pre,
                "action_post": self.settings.custom_action_post,
                "control_max_duration": self.settings.custom_control_max,
            }

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        plan_path = CACHE_DIR / f"{self.video_path.stem}_rough_plan.json"
        plan = build_rough_cut_plan(
            analysis_data=analysis_data,
            output_plan_path=plan_path,
            profile_key=self.settings.cut_profile,
            custom_params=custom_params,
        )

        self.progress.emit(88, "status_exporting_xml", {})
        check_cancelled("rough_cut_export", self.controller)
        fmt = self.settings.editor_format
        stem = self.video_path.stem

        if fmt in {"davinci", "both"}:
            fcpxml_out = out_dir / f"{stem}_rough_cut.fcpxml"
            export_davinci_fcpxml(plan, fcpxml_out, reuse_wav=True)

        if fmt in {"premiere", "both"}:
            xml_out = out_dir / f"{stem}_premiere.xml"
            export_premiere_xml(plan, xml_out, reuse_wav=True)

        self.progress.emit(100, "status_exporting_xml", {})
        summary = plan["ozet"]
        self.completed.emit(
            "rough_cut",
            {
                "clips": summary["klip_sayisi"],
                "raw_min": f"{summary['ham_sure_dk']:.1f}",
                "cut_min": f"{summary['kaba_kurgu_sure_dk']:.1f}",
                "saved": f"{summary['kazanc_yuzde']:.0f}",
                "output_dir": str(out_dir),
            },
        )

    def _run_shorts(self) -> None:
        out_dir = self.settings.resolved_output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)

        probe = probe_media(self.video_path)
        tracks = detect_audio_tracks(
            self.video_path,
            probe["ses_akislari"],
            mic_override=self.mic_track,
            game_override=self.game_track,
            quick_scan=True,
            duration_sec=float(probe["video"]["sure_sn"]),
        )
        mic_stream_idx = int(tracks["mikrofon_indeks"])
        game_stream_idx = int(tracks["oyun_indeks"])

        tr_cache = build_transcript_cache_path(
            video_path=self.video_path,
            audio_stream_index=mic_stream_idx,
            language=self.settings.speech_lang,
            model_name="large-v3",
            initial_prompt=self.settings.initial_prompt,
        )

        engine = self.settings.shorts_engine
        style = self.settings.shorts_style
        out_mode = self.settings.shorts_output_mode
        if out_mode not in (
            "mp4_only",
            "mp4_davinci",
            "mp4_premiere",
            "davinci_only",
            "premiere_only",
        ):
            out_mode = "mp4_davinci"
        want_mp4 = out_mode in ("mp4_only", "mp4_davinci", "mp4_premiere")
        want_davinci = out_mode in ("mp4_davinci", "davinci_only")
        want_premiere = out_mode in ("mp4_premiere", "premiere_only")
        action_energy: dict[str, Any] | None = None
        created_files: list[str] = []
        mp4_count = 0
        xml_count = 0
        txt_count = 0

        with tempfile.TemporaryDirectory(prefix="kliptakt_job_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            self.controller.register_temp_dir(str(tmp_path))
            try:
                if style == "montage":
                    transcript: TranscriptResult | None = None
                    if tr_cache.is_file():
                        cached = TranscriptResult.load_json(tr_cache)
                        if cached.segments or cached.checked_with_retry:
                            transcript = cached
                    if transcript is None and self.settings.shorts_engine != "fast":
                        self.progress.emit(6, "status_extracting_audio", {})
                        mic_wav = tmp_path / "shorts_mic_16k.wav"
                        extract_16k_mono_wav(
                            self.video_path, mic_wav, audio_stream_index=mic_stream_idx
                        )
                        self.progress.emit(14, "status_transcribing", {})
                        transcript = transcribe_in_subprocess(
                            wav_path=mic_wav,
                            output_json_path=tr_cache,
                            video_name=self.video_path.name,
                            model_name="large-v3",
                            device=self.settings.hardware,
                            language=self.settings.speech_lang,
                            initial_prompt=self.settings.initial_prompt,
                            progress_callback=lambda r: self.progress.emit(
                                14 + int(round(r * 26)), "status_transcribing", {}
                            ),
                        )

                    self.progress.emit(42, "status_analyzing_peaks", {})
                    game_wav = tmp_path / "shorts_game_16k.wav"
                    extract_16k_mono_wav(
                        self.video_path, game_wav, audio_stream_index=game_stream_idx
                    )
                    game_arr, game_sr = load_wav_as_numpy(game_wav)
                    action_energy = analyze_action_peaks(game_arr, game_sr)

                    self.progress.emit(54, "status_selecting_shorts", {})
                    vid_info = probe["video"]
                    sequences = build_montage_sequences(
                        video_path=self.video_path,
                        action_energy=action_energy,
                        transcript=transcript,
                        video_width=int(vid_info.get("genislik") or 1920),
                        video_height=int(vid_info.get("yukseklik") or 1080),
                        duration_sec=float(vid_info.get("sure_sn") or 0.0),
                        target_min_sec=35.0,
                        target_max_sec=50.0,
                        max_montages=3,
                        enable_visual_check=True,
                        progress_callback=lambda r: self.progress.emit(
                            54 + int(round(r * 20)), "status_selecting_shorts", {}
                        ),
                    )
                    check_cancelled("shorts_montage", self.controller)
                    if not sequences:
                        self.progress.emit(100, "status_selecting_shorts", {})
                        self.completed.emit(
                            "shorts",
                            {"count": 0, "output_dir": str(out_dir)},
                        )
                        return

                    total = len(sequences)
                    stem = self.video_path.stem
                    status_step = "status_rendering_short" if want_mp4 else "status_exporting_xml"
                    for idx, seq in enumerate(sequences, start=1):
                        check_cancelled("shorts_render", self.controller)
                        pct = 75 + int(round(((idx - 1) / total) * 24))
                        self.progress.emit(
                            pct,
                            status_step,
                            {"current": idx, "total": total} if want_mp4 else {},
                        )
                        out_mp4 = out_dir / f"{stem}_montage_{idx:02d}.mp4"
                        out_txt = out_dir / f"{stem}_montage_{idx:02d}.txt"

                        if want_mp4:
                            render_montage_video(
                                source_video=self.video_path,
                                hits=seq.hits,
                                output_mp4_path=out_mp4,
                                audio_stream_indices=[game_stream_idx, mic_stream_idx],
                                tmp_dir=tmp_path,
                            )
                            created_files.append(out_mp4.name)
                            mp4_count += 1

                        summary_clip = SelectedShortClip(
                            start_str=format_hh_mm_ss(seq.window_start_sec),
                            end_str=format_hh_mm_ss(seq.window_end_sec),
                            start_sec=seq.window_start_sec,
                            end_sec=seq.window_start_sec + seq.total_duration_sec,
                            title=seq.title,
                            description=seq.description,
                            reason=seq.reason,
                        )
                        save_short_metadata_txt(
                            clip=summary_clip,
                            txt_path=out_txt,
                            labels=self.txt_labels,
                        )
                        created_files.append(out_txt.name)
                        txt_count += 1

                        if want_davinci or want_premiere:
                            nle_plan = build_montage_nle_plan(self.video_path, seq, tracks)
                            if want_davinci:
                                fcpxml_path = out_dir / f"{stem}_montage_{idx:02d}.fcpxml"
                                export_davinci_fcpxml(
                                    nle_plan,
                                    fcpxml_path,
                                    reuse_wav=True,
                                    vertical_9x16=True,
                                )
                                created_files.append(fcpxml_path.name)
                                xml_count += 1
                            if want_premiere:
                                xml_path = out_dir / f"{stem}_montage_{idx:02d}.xml"
                                export_premiere_xml(
                                    nle_plan,
                                    xml_path,
                                    reuse_wav=True,
                                    vertical_9x16=True,
                                )
                                created_files.append(xml_path.name)
                                xml_count += 1

                    self.progress.emit(
                        100,
                        status_step,
                        {"current": total, "total": total} if want_mp4 else {},
                    )
                    self.completed.emit(
                        "shorts",
                        {
                            "count": total,
                            "mp4_count": mp4_count,
                            "xml_count": xml_count,
                            "txt_count": txt_count,
                            "files": created_files,
                            "output_mode": out_mode,
                            "output_dir": str(out_dir),
                        },
                    )
                    return

                transcript: TranscriptResult | None = None
                if tr_cache.is_file():
                    cached = TranscriptResult.load_json(tr_cache)
                    if cached.segments or cached.checked_with_retry:
                        self.progress.emit(45, "status_cache_hit", {})
                        transcript = cached

                if transcript is None:
                    self.progress.emit(6, "status_extracting_audio", {})
                    mic_wav = tmp_path / "shorts_mic_16k.wav"
                    extract_16k_mono_wav(self.video_path, mic_wav, audio_stream_index=mic_stream_idx)

                    self.progress.emit(14, "status_transcribing", {})
                    # Always run faster-whisper in isolated child process so 100% of VRAM is freed
                    # immediately upon completion before Ollama loads its LLM on 4-6 GB GPUs!
                    transcript = transcribe_in_subprocess(
                        wav_path=mic_wav,
                        output_json_path=tr_cache,
                        video_name=self.video_path.name,
                        model_name="large-v3",
                        device=self.settings.hardware,
                        language=self.settings.speech_lang,
                        initial_prompt=self.settings.initial_prompt,
                        progress_callback=lambda r: self.progress.emit(
                            14 + int(round(r * 38)), "status_transcribing", {}
                        ),
                    )

                if engine == "fast" or not transcript.segments:
                    self.progress.emit(54, "status_analyzing_peaks", {})
                    game_wav = tmp_path / "shorts_game_16k.wav"
                    extract_16k_mono_wav(self.video_path, game_wav, audio_stream_index=game_stream_idx)
                    game_arr, game_sr = load_wav_as_numpy(game_wav)
                    action_energy = analyze_action_peaks(game_arr, game_sr)

                self.progress.emit(58, "status_selecting_shorts", {})
                check_cancelled("shorts_select", self.controller)
                if not transcript.segments:
                    clips = select_clips_fast_no_ai(
                        transcript=transcript,
                        action_energy=action_energy,
                        min_duration=35,
                        max_duration=50,
                    )
                elif engine == "ollama":
                    clips = select_clips_ollama(
                        transcript=transcript,
                        model_name=self.settings.ollama_model,
                        min_duration=35,
                        max_duration=50,
                        progress_callback=lambda r: self.progress.emit(
                            58 + int(round(r * 16)), "status_selecting_shorts", {}
                        ),
                    )
                elif engine == "gemini":
                    clips = select_clips_gemini(
                        transcript=transcript,
                        api_key=self.settings.resolved_gemini_key(),
                        model_name=self.settings.gemini_model,
                        min_duration=35,
                        max_duration=50,
                        progress_callback=lambda r: self.progress.emit(
                            58 + int(round(r * 16)), "status_selecting_shorts", {}
                        ),
                    )
                else:
                    clips = select_clips_fast_no_ai(
                        transcript=transcript,
                        action_energy=action_energy,
                        min_duration=35,
                        max_duration=50,
                    )

                check_cancelled("shorts_select", self.controller)
                if not clips:
                    self.progress.emit(100, "status_selecting_shorts", {})
                    self.completed.emit(
                        "shorts",
                        {"count": 0, "output_dir": str(out_dir)},
                    )
                    return

                total = len(clips)
                stem = self.video_path.stem
                status_step = "status_rendering_short" if want_mp4 else "status_exporting_xml"
                for idx, clip in enumerate(clips, start=1):
                    check_cancelled("shorts_render", self.controller)
                    pct = 75 + int(round(((idx - 1) / total) * 24))
                    self.progress.emit(
                        pct,
                        status_step,
                        {"current": idx, "total": total} if want_mp4 else {},
                    )

                    out_mp4 = out_dir / f"{stem}_shorts_{idx:02d}.mp4"
                    out_txt = out_dir / f"{stem}_shorts_{idx:02d}.txt"

                    reframe_shots = None
                    vid_info = probe["video"]
                    src_w = int(vid_info.get("genislik") or 1920)
                    src_h = int(vid_info.get("yukseklik") or 1080)

                    if self.settings.framing_mode == "split_facecam":
                        reframe_shots = compute_hybrid_split_shots(
                            video_path=self.video_path,
                            start_sec=clip.start_sec,
                            end_sec=clip.end_sec,
                            src_width=src_w,
                            src_height=src_h,
                        )
                    elif self.settings.framing_mode == "podcast":
                        reframe_shots = compute_reframe_shots(
                            video_path=self.video_path,
                            start_sec=clip.start_sec,
                            end_sec=clip.end_sec,
                            src_width=src_w,
                            src_height=src_h,
                            framing_mode="podcast",
                        )

                    check_cancelled("shorts_render", self.controller)
                    eff_margin_v = recommended_subtitle_margin_v(
                        reframe_shots, self.settings.subtitle_margin_v
                    )

                    if want_mp4:
                        # Pure ASCII temporary ASS filename avoids libass filter escaping issues
                        ass_path = tmp_path / f"sub_clip_{idx:02d}.ass"
                        line_count = generate_ass_subtitles(
                            transcript=transcript,
                            clip_start_sec=clip.start_sec,
                            clip_end_sec=clip.end_sec,
                            ass_path=ass_path,
                            margin_v=eff_margin_v,
                        )
                        render_short_video(
                            source_video=self.video_path,
                            clip=clip,
                            ass_subtitle_path=ass_path,
                            output_mp4_path=out_mp4,
                            burn_subtitles=line_count > 0,
                            audio_stream_indices=[game_stream_idx, mic_stream_idx],
                            reframe_shots=reframe_shots,
                        )
                        created_files.append(out_mp4.name)
                        mp4_count += 1

                    save_short_metadata_txt(
                        clip=clip,
                        txt_path=out_txt,
                        labels=self.txt_labels,
                    )
                    created_files.append(out_txt.name)
                    txt_count += 1

                    if want_davinci or want_premiere:
                        nle_plan = build_short_nle_plan(
                            self.video_path,
                            clip,
                            tracks,
                            reframe_shots=reframe_shots,
                        )
                        if want_davinci:
                            fcpxml_path = out_dir / f"{stem}_shorts_{idx:02d}.fcpxml"
                            export_davinci_fcpxml(
                                nle_plan,
                                fcpxml_path,
                                reuse_wav=True,
                                vertical_9x16=True,
                            )
                            created_files.append(fcpxml_path.name)
                            xml_count += 1
                        if want_premiere:
                            xml_path = out_dir / f"{stem}_shorts_{idx:02d}.xml"
                            export_premiere_xml(
                                nle_plan,
                                xml_path,
                                reuse_wav=True,
                                vertical_9x16=True,
                            )
                            created_files.append(xml_path.name)
                            xml_count += 1
            finally:
                self.controller.unregister_temp_dir(str(tmp_path))

        self.progress.emit(
            100,
            status_step,
            {"current": total, "total": total} if want_mp4 else {},
        )
        self.completed.emit(
            "shorts",
            {
                "count": len(clips),
                "mp4_count": mp4_count,
                "xml_count": xml_count,
                "txt_count": txt_count,
                "files": created_files,
                "output_mode": out_mode,
                "output_dir": str(out_dir),
            },
        )


class TrackPickerDialog(QDialog):
    """Lightweight pop-up when the user clicks 'Game: T1 · Mic: T2' to override audio tracks."""

    def __init__(
        self,
        tracks: list[dict[str, Any]],
        current_game_no: int,
        current_mic_no: int,
        i18n: I18n,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.i18n = i18n
        self.selected_game = current_game_no
        self.selected_mic = current_mic_no

        self.setWindowTitle(self.i18n.t("track_picker_title"))
        self.setMinimumWidth(380)
        self.setModal(True)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(14)

        form = QFormLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(10)

        self.combo_game = QComboBox()
        self.combo_mic = QComboBox()

        role_map = {
            "mikrofon": self.i18n.t("role_mic"),
            "oyun": self.i18n.t("role_game"),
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

        idx_g = self.combo_game.findData(current_game_no)
        if idx_g >= 0:
            self.combo_game.setCurrentIndex(idx_g)
        idx_m = self.combo_mic.findData(current_mic_no)
        if idx_m >= 0:
            self.combo_mic.setCurrentIndex(idx_m)

        form.addRow(self.i18n.t("track_game_label"), self.combo_game)
        form.addRow(self.i18n.t("track_mic_label"), self.combo_mic)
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
        self.selected_game = int(self.combo_game.currentData() or 1)
        self.selected_mic = int(self.combo_mic.currentData() or 1)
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

        self.active_mode = "rough_cut"  # "rough_cut" | "shorts"
        self.current_video: Path | None = None
        self.current_probe: dict[str, Any] = {}
        self.current_tracks: list[dict[str, Any]] = []
        self.mic_track_no: int | None = None
        self.game_track_no: int | None = None
        self.last_output_dir: Path = self.settings.resolved_output_dir()

        self._inspect_worker: MediaInspectWorker | None = None
        self._proc_worker: ProcessingWorker | None = None
        self._is_cancelling: bool = False

        self.setWindowTitle(self.i18n.t("app_title"))
        self.setMinimumSize(680, 470)
        self.resize(740, 500)

        self._build_hud()
        self._retranslate_ui()
        self._apply_mode_visuals()

    def _build_hud(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(28, 22, 28, 24)
        root.setSpacing(20)

        # ==================== 1. TOP BAR ====================
        top_bar = QHBoxLayout()
        top_bar.setSpacing(12)

        self.lbl_brand = QLabel("KlipTakt")
        self.lbl_brand.setStyleSheet(
            "font-size: 21px; font-weight: 800; letter-spacing: 0.6px; color: #F8FAFC;"
        )
        top_bar.addWidget(self.lbl_brand)
        top_bar.addStretch(1)

        # 2-Way Neon Segmented Mode Switch ("Rough Cut" | "Shorts")
        seg_frame = QFrame()
        seg_frame.setObjectName("SegmentedBar")
        seg_lay = QHBoxLayout(seg_frame)
        seg_lay.setContentsMargins(4, 4, 4, 4)
        seg_lay.setSpacing(6)

        self.btn_mode_rough = QPushButton()
        self.btn_mode_rough.setObjectName("ModeTab")
        self.btn_mode_rough.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_mode_rough.clicked.connect(lambda: self._switch_mode("rough_cut"))
        seg_lay.addWidget(self.btn_mode_rough)

        self.btn_mode_shorts = QPushButton()
        self.btn_mode_shorts.setObjectName("ModeTab")
        self.btn_mode_shorts.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_mode_shorts.clicked.connect(lambda: self._switch_mode("shorts"))
        seg_lay.addWidget(self.btn_mode_shorts)

        # Subtle neon glow on segmented bar
        glow = QGraphicsDropShadowEffect(self)
        glow.setBlurRadius(24)
        glow.setOffset(0, 0)
        glow.setColor(QColor(34, 211, 238, 65))
        seg_frame.setGraphicsEffect(glow)

        top_bar.addWidget(seg_frame)
        top_bar.addStretch(1)

        self.btn_settings = QPushButton("⚙")
        self.btn_settings.setObjectName("GearButton")
        self.btn_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_settings.clicked.connect(self._open_settings)
        top_bar.addWidget(self.btn_settings)

        root.addLayout(top_bar)

        # ==================== 2. CENTER DROP ZONE / FILE CARD ====================
        self.drop_zone = DropZoneFrame()
        self.drop_zone.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.drop_zone.clicked_empty.connect(self._browse_video)
        self.drop_zone.file_dropped.connect(self._load_video_path)

        dz_lay = QVBoxLayout(self.drop_zone)
        dz_lay.setContentsMargins(24, 20, 24, 20)

        self.center_stack = QStackedWidget()

        # Page 0: Empty Drop Prompt
        empty_page = QWidget()
        empty_page.setStyleSheet("background: transparent;")
        ep_lay = QVBoxLayout(empty_page)
        ep_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ep_lay.setSpacing(8)

        icon_lbl = QLabel("🎬")
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setStyleSheet("font-size: 36px;")
        ep_lay.addWidget(icon_lbl)

        self.lbl_drop_title = QLabel()
        self.lbl_drop_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_drop_title.setWordWrap(True)
        self.lbl_drop_title.setStyleSheet("font-size: 15px; font-weight: 600; color: #F1F5F9;")
        ep_lay.addWidget(self.lbl_drop_title)

        self.lbl_drop_sub = QLabel()
        self.lbl_drop_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_drop_sub.setWordWrap(True)
        self.lbl_drop_sub.setStyleSheet("font-size: 12px; color: #64748B;")
        ep_lay.addWidget(self.lbl_drop_sub)

        self.center_stack.addWidget(empty_page)

        # Page 1: Loaded File Card + 1-Line Clickable Track Summary
        loaded_page = QWidget()
        loaded_page.setStyleSheet("background: transparent;")
        lp_lay = QVBoxLayout(loaded_page)
        lp_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lp_lay.setSpacing(12)

        file_card = QFrame()
        file_card.setObjectName("FileCard")
        fc_lay = QHBoxLayout(file_card)
        fc_lay.setContentsMargins(14, 12, 14, 12)
        fc_lay.setSpacing(16)

        self.lbl_thumb = QLabel()
        self.lbl_thumb.setFixedSize(128, 72)
        self.lbl_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_thumb.setStyleSheet(
            "background-color: #0F172A; border: 1px solid rgba(148,163,184,0.2); "
            "border-radius: 8px; color: #475569; font-size: 20px;"
        )
        self.lbl_thumb.setText("▶")
        fc_lay.addWidget(self.lbl_thumb)

        meta_lay = QVBoxLayout()
        meta_lay.setSpacing(4)
        self.lbl_file_name = QLabel()
        self.lbl_file_name.setStyleSheet("font-size: 14px; font-weight: 700; color: #F8FAFC;")
        self.lbl_file_name.setWordWrap(True)
        meta_lay.addWidget(self.lbl_file_name)

        self.lbl_file_duration = QLabel()
        self.lbl_file_duration.setStyleSheet("font-size: 12px; color: #94A3B8;")
        meta_lay.addWidget(self.lbl_file_duration)
        fc_lay.addLayout(meta_lay, 1)

        self.btn_remove_file = QPushButton("×")
        self.btn_remove_file.setObjectName("RemoveFileBtn")
        self.btn_remove_file.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_remove_file.clicked.connect(self._clear_video)
        fc_lay.addWidget(self.btn_remove_file, 0, Qt.AlignmentFlag.AlignTop)

        lp_lay.addWidget(file_card)

        # Single-line clickable pill bar (Track + Shorts Mode + Framing + Shorts Output)
        track_row = QHBoxLayout()
        track_row.setSpacing(6)
        track_row.addStretch(1)
        self.btn_track_summary = QPushButton()
        self.btn_track_summary.setObjectName("TrackPill")
        self.btn_track_summary.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed
        )
        self.btn_track_summary.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_track_summary.clicked.connect(self._open_track_picker)
        track_row.addWidget(self.btn_track_summary)

        self.btn_shorts_mode = QPushButton()
        self.btn_shorts_mode.setObjectName("TrackPill")
        self.btn_shorts_mode.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed
        )
        self.btn_shorts_mode.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_shorts_mode.clicked.connect(self._open_shorts_mode_menu)
        track_row.addWidget(self.btn_shorts_mode)

        self.btn_shorts_framing = QPushButton()
        self.btn_shorts_framing.setObjectName("TrackPill")
        self.btn_shorts_framing.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed
        )
        self.btn_shorts_framing.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_shorts_framing.clicked.connect(self._open_shorts_framing_menu)
        track_row.addWidget(self.btn_shorts_framing)

        self.btn_shorts_output = QPushButton()
        self.btn_shorts_output.setObjectName("TrackPill")
        self.btn_shorts_output.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed
        )
        self.btn_shorts_output.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_shorts_output.clicked.connect(self._open_shorts_output_menu)
        track_row.addWidget(self.btn_shorts_output)
        track_row.addStretch(1)
        lp_lay.addLayout(track_row)

        self.center_stack.addWidget(loaded_page)
        dz_lay.addWidget(self.center_stack)
        root.addWidget(self.drop_zone, 1)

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
        self.btn_mode_rough.setText(self.i18n.t("mode_rough_cut"))
        self.btn_mode_shorts.setText(self.i18n.t("mode_shorts"))
        self.btn_settings.setToolTip(self.i18n.t("settings_tooltip"))

        self.lbl_drop_title.setText(self.i18n.t("drop_title"))
        self.lbl_drop_sub.setText(self.i18n.t("drop_subtitle"))
        self.btn_remove_file.setToolTip(self.i18n.t("remove_file_tooltip"))
        self.btn_track_summary.setToolTip(self.i18n.t("track_summary_tooltip"))
        self.btn_shorts_mode.setToolTip(self.i18n.t("shorts_mode_tooltip"))
        self.btn_shorts_framing.setToolTip(self.i18n.t("shorts_framing_tooltip"))
        self.btn_shorts_output.setToolTip(self.i18n.t("shorts_output_tooltip"))

        self.btn_start.setText(self.i18n.t("btn_start"))
        self.btn_cancel.setText(self.i18n.t("btn_cancel_run"))
        self.btn_open_output.setText(self.i18n.t("btn_open_output"))
        self.btn_run_again.setText(self.i18n.t("btn_new_run"))

        self._refresh_track_pill_text()
        self._refresh_shorts_mode_pill()
        self._refresh_shorts_framing_pill()
        self._refresh_shorts_output_pill()
        self._refresh_bottom_info_line()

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
            self._refresh_bottom_info_line()

    def _apply_mode_visuals(self) -> None:
        is_rough = self.active_mode == "rough_cut"
        self.btn_mode_rough.setProperty("active", "true" if is_rough else "false")
        self.btn_mode_shorts.setProperty("active", "false" if is_rough else "true")
        for btn in (self.btn_mode_rough, self.btn_mode_shorts):
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        self.btn_track_summary.setVisible(self.current_video is not None)
        self.btn_shorts_mode.setVisible((not is_rough) and self.current_video is not None)
        self.btn_shorts_framing.setVisible((not is_rough) and self.current_video is not None)
        self.btn_shorts_output.setVisible((not is_rough) and self.current_video is not None)
        self._refresh_shorts_mode_pill()
        self._refresh_shorts_framing_pill()
        self._refresh_shorts_output_pill()
        self._refresh_bottom_info_line()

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
        else:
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

        size_mb = path.stat().st_size / (1024 * 1024)
        self.lbl_file_name.setText(path.name)
        self.lbl_file_duration.setText(_format_file_size(size_mb))
        self.lbl_thumb.setPixmap(QPixmap())
        self.lbl_thumb.setText("▶")

        self.btn_track_summary.setText(self.i18n.t("probing_tracks"))
        self.btn_track_summary.setEnabled(False)
        self.btn_track_summary.setVisible(True)
        self.btn_shorts_mode.setVisible(self.active_mode == "shorts")
        self.btn_shorts_framing.setVisible(self.active_mode == "shorts")
        self.btn_shorts_output.setVisible(self.active_mode == "shorts")
        self._refresh_shorts_mode_pill()
        self._refresh_shorts_framing_pill()
        self._refresh_shorts_output_pill()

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

    def _on_inspect_failed(self, err: str) -> None:
        self.btn_track_summary.setText("T1")
        self.btn_track_summary.setEnabled(False)

    def _refresh_track_pill_text(self) -> None:
        if self.current_video is None:
            return
        if not self.current_tracks:
            self.btn_track_summary.setText(self.i18n.t("probing_tracks"))
            return
        if len(self.current_tracks) == 1:
            self.btn_track_summary.setText(self.i18n.t("track_summary_single"))
        else:
            self.btn_track_summary.setText(
                self.i18n.t(
                    "track_summary",
                    game=self.game_track_no or 1,
                    mic=self.mic_track_no or 1,
                )
            )

    def _open_track_picker(self) -> None:
        if len(self.current_tracks) < 1:
            return
        dlg = TrackPickerDialog(
            tracks=self.current_tracks,
            current_game_no=self.game_track_no or 1,
            current_mic_no=self.mic_track_no or 1,
            i18n=self.i18n,
            parent=self,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.game_track_no = dlg.selected_game
            self.mic_track_no = dlg.selected_mic
            self._refresh_track_pill_text()
            if self.bottom_stack.currentIndex() == 2:
                self.bottom_stack.setCurrentIndex(0)

    def _refresh_shorts_mode_pill(self) -> None:
        is_montage = self.settings.shorts_style == "montage"
        mode_lbl = self.i18n.t(
            "shorts_mode_short_montage" if is_montage else "shorts_mode_short_story"
        )
        self.btn_shorts_mode.setText(self.i18n.t("shorts_mode_pill_fmt", mode=mode_lbl))

    def _open_shorts_mode_menu(self) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            return
        is_montage = self.settings.shorts_style == "montage"
        menu = QMenu(self)

        story_prefix = "✓  " if not is_montage else "    "
        montage_prefix = "✓  " if is_montage else "    "

        act_story = QAction(story_prefix + self.i18n.t("shorts_menu_story"), menu)
        act_story.setCheckable(True)
        act_story.setChecked(not is_montage)

        act_montage = QAction(montage_prefix + self.i18n.t("shorts_menu_montage"), menu)
        act_montage.setCheckable(True)
        act_montage.setChecked(is_montage)

        menu.addAction(act_story)
        menu.addAction(act_montage)

        chosen = menu.exec(
            self.btn_shorts_mode.mapToGlobal(self.btn_shorts_mode.rect().bottomLeft())
        )
        if chosen is act_story:
            new_style = "story"
        elif chosen is act_montage:
            new_style = "montage"
        else:
            return

        if new_style != self.settings.shorts_style:
            self.settings.shorts_style = new_style
            self.settings.save()
        self._refresh_shorts_mode_pill()
        self._refresh_bottom_info_line()
        if self.bottom_stack.currentIndex() == 2:
            self.bottom_stack.setCurrentIndex(0)

    def _refresh_shorts_framing_pill(self) -> None:
        cur = self.settings.framing_mode
        if cur not in ("center", "podcast", "split_facecam"):
            cur = "center"
        frame_lbl = self.i18n.t(f"shorts_framing_short_{cur}")
        self.btn_shorts_framing.setText(self.i18n.t("shorts_framing_pill_fmt", frame=frame_lbl))

    def _open_shorts_framing_menu(self) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            return
        cur = self.settings.framing_mode
        menu = QMenu(self)
        action_map: dict[QAction, str] = {}

        for code in ("center", "podcast", "split_facecam"):
            active = cur == code
            act = QAction(
                ("✓  " if active else "    ") + self.i18n.t(f"shorts_framing_menu_{code}"),
                menu,
            )
            act.setCheckable(True)
            act.setChecked(active)
            menu.addAction(act)
            action_map[act] = code

        chosen = menu.exec(
            self.btn_shorts_framing.mapToGlobal(self.btn_shorts_framing.rect().bottomLeft())
        )
        new_mode = action_map.get(chosen)
        if not new_mode:
            return

        if new_mode != self.settings.framing_mode:
            self.settings.framing_mode = new_mode
            self.settings.save()
        self._refresh_shorts_framing_pill()
        if self.bottom_stack.currentIndex() == 2:
            self.bottom_stack.setCurrentIndex(0)

    def _refresh_shorts_output_pill(self) -> None:
        valid = {
            "mp4_only",
            "mp4_davinci",
            "mp4_premiere",
            "davinci_only",
            "premiere_only",
        }
        cur = self.settings.shorts_output_mode
        if cur not in valid:
            cur = "mp4_davinci"
        out_lbl = self.i18n.t(f"shorts_out_short_{cur}")
        self.btn_shorts_output.setText(self.i18n.t("shorts_output_pill_fmt", out=out_lbl))

    def _open_shorts_output_menu(self) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            return
        cur = self.settings.shorts_output_mode
        menu = QMenu(self)

        action_map: dict[QAction, str] = {}
        mp4_group = ("mp4_only", "mp4_davinci", "mp4_premiere")
        xml_group = ("davinci_only", "premiere_only")

        for code in mp4_group:
            active = cur == code
            prefix = "✓  " if active else "    "
            act = QAction(prefix + self.i18n.t(f"shorts_out_menu_{code}"), menu)
            act.setCheckable(True)
            act.setChecked(active)
            menu.addAction(act)
            action_map[act] = code

        menu.addSeparator()

        for code in xml_group:
            active = cur == code
            prefix = "✓  " if active else "    "
            act = QAction(prefix + self.i18n.t(f"shorts_out_menu_{code}"), menu)
            act.setCheckable(True)
            act.setChecked(active)
            menu.addAction(act)
            action_map[act] = code

        chosen = menu.exec(
            self.btn_shorts_output.mapToGlobal(self.btn_shorts_output.rect().bottomLeft())
        )
        new_mode = action_map.get(chosen)
        if not new_mode:
            return
        if new_mode != self.settings.shorts_output_mode:
            self.settings.shorts_output_mode = new_mode
            self.settings.save()
        self._refresh_shorts_output_pill()
        self._refresh_bottom_info_line()
        if self.bottom_stack.currentIndex() == 2:
            self.bottom_stack.setCurrentIndex(0)

    def _clear_video(self) -> None:
        if self._proc_worker is not None and self._proc_worker.isRunning():
            return
        self.current_video = None
        self.current_probe = {}
        self.current_tracks = []
        self.drop_zone.set_has_file(False)
        self.center_stack.setCurrentIndex(0)
        self.bottom_stack.setCurrentIndex(0)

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
        self.btn_mode_shorts.setEnabled(not locked)
        self.btn_settings.setEnabled(not locked)
        self.btn_remove_file.setEnabled(not locked)
        self.btn_track_summary.setEnabled((not locked) and len(self.current_tracks) >= 1)
        self.btn_shorts_mode.setEnabled(not locked)
        self.btn_shorts_framing.setEnabled(not locked)
        self.btn_shorts_output.setEnabled(not locked)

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
        else:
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


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("KlipTakt")
    app.setStyleSheet(DARK_GLASS_QSS)
    win = KlipTaktWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
