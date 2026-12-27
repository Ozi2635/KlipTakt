"""Headless (PySide6-free) Rough Cut and Vertical Shorts orchestration pipelines.
Can be executed directly from CLI scripts, tests, or wrapped inside a thin Qt QThread worker.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tempfile
from typing import Any, Callable

from core import CACHE_DIR, build_plan_cache_path, get_unique_path
from core.audio_analyzer import analyze_action_peaks, detect_audio_tracks, probe_media
from core.cancellation import (
    ProcessController,
    check_cancelled,
    get_active_controller,
    set_active_controller,
)
from core.rough_cut import analyze_video_for_rough_cut, build_rough_cut_plan
from core.ai_edit import (
    DEFAULT_GEMINI_MODEL,
    build_ai_edit_blocks,
    build_ai_edit_plan,
    run_ai_block_selection,
)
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
    extract_speech_16k_mono_wav,
    format_hh_mm_ss,
    load_wav_as_numpy,
    transcribe_in_subprocess,
)
from exporters.davinci_fcpxml import export_davinci_fcpxml
from exporters.premiere_xml import export_premiere_xml

ProgressCallback = Callable[[int, str, dict[str, Any]], None]

VALID_SHORTS_OUTPUT_MODES = (
    "mp4_only",
    "mp4_davinci",
    "mp4_premiere",
    "davinci_only",
    "premiere_only",
)


@dataclass
class RoughCutConfig:
    output_dir: Path
    speech_lang: str = "auto"
    hardware: str = "auto"
    editor_format: str = "davinci"  # "davinci" | "premiere" | "both"
    cut_profile: str = "relaxed"
    use_custom_cut: bool = False
    custom_pad_start: float = 0.65
    custom_pad_end: float = 0.75
    custom_max_silence: float = 5.5
    custom_merge_gap: float = 5.5
    custom_action_pre: float = 10.0
    custom_action_post: float = 7.5
    custom_control_max: float = 90.0
    initial_prompt: str = ""
    mic_track: int | None = None
    game_track: int | None = None
    secondary_speech_track: int | None = None
    model_name: str = "large-v3"
    video_encoder: str = "auto"  # "auto" | "cpu"
    use_cache: bool = True


@dataclass
class ShortsConfig:
    output_dir: Path
    speech_lang: str = "auto"
    hardware: str = "auto"
    shorts_engine: str = "fast"  # "ollama" | "gemini" | "fast"
    shorts_style: str = "story"  # "story" | "montage"
    montage_game_profile: str = "generic"  # "generic" | "war_thunder"
    framing_mode: str = "center"  # "center" | "podcast" | "split_facecam"
    shorts_output_mode: str = "mp4_davinci"
    ollama_model: str = "qwen2.5:7b"
    ollama_url: str = "http://localhost:11434"
    gemini_api_key: str = ""
    gemini_model: str = DEFAULT_GEMINI_MODEL
    initial_prompt: str = ""
    subtitle_margin_v: int = 520
    txt_labels: dict[str, str] = field(default_factory=dict)
    mic_track: int | None = None
    game_track: int | None = None
    secondary_speech_track: int | None = None
    model_name: str = "large-v3"
    video_encoder: str = "auto"  # "auto" | "cpu"


def _emit(
    progress_callback: ProgressCallback | None,
    pct: int,
    status_key: str,
    params: dict[str, Any] | None = None,
) -> None:
    if progress_callback is not None:
        progress_callback(pct, status_key, params or {})


def run_rough_cut_pipeline(
    video_path: Path,
    config: RoughCutConfig,
    controller: ProcessController | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Execute the Rough Cut analysis, planning, and NLE XML export pipeline."""
    prev_ctrl = get_active_controller()
    if controller is not None:
        set_active_controller(controller)
    try:
        eff_ctrl = controller if controller is not None else prev_ctrl
        check_cancelled("rough_cut", eff_ctrl)

        out_dir = Path(config.output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        def _on_stage(ratio: float, stage_key: str) -> None:
            status_map = {
                "extracting_audio": "status_extracting_audio",
                "analyzing_peaks": "status_analyzing_peaks",
                "transcribing": "status_transcribing",
                "cache_hit": "status_cache_hit",
            }
            _emit(
                progress_callback,
                int(round(ratio * 78)),
                status_map.get(stage_key, "status_transcribing"),
            )

        _, analysis_data = analyze_video_for_rough_cut(
            video_path=video_path,
            mic_track=config.mic_track,
            game_track=config.game_track,
            secondary_speech_track=config.secondary_speech_track,
            language=config.speech_lang,
            model_name=config.model_name,
            device=config.hardware,
            initial_prompt=config.initial_prompt,
            use_cache=config.use_cache,
            progress_callback=_on_stage,
        )

        _emit(progress_callback, 82, "status_planning")
        custom_params: dict[str, float] | None = None
        if config.use_custom_cut:
            custom_params = {
                "pad_start": config.custom_pad_start,
                "pad_end": config.custom_pad_end,
                "max_silence": config.custom_max_silence,
                "merge_gap": config.custom_merge_gap,
                "action_pre": config.custom_action_pre,
                "action_post": config.custom_action_post,
                "control_max_duration": config.custom_control_max,
            }

        plan_path = build_plan_cache_path(video_path, "rough", cache_dir=CACHE_DIR)
        plan = build_rough_cut_plan(
            analysis_data=analysis_data,
            output_plan_path=plan_path,
            profile_key=config.cut_profile,
            custom_params=custom_params,
        )

        _emit(progress_callback, 88, "status_exporting_xml")
        check_cancelled("rough_cut_export", eff_ctrl)
        fmt = config.editor_format
        stem = video_path.stem
        created_files: list[str] = []
        output_files: list[str] = []

        if fmt in {"davinci", "both"}:
            fcpxml_out = get_unique_path(out_dir / f"{stem}_rough_cut.fcpxml")
            export_davinci_fcpxml(plan, fcpxml_out, reuse_wav=True)
            created_files.append(fcpxml_out.name)
            output_files.append(str(fcpxml_out))

        if fmt in {"premiere", "both"}:
            xml_out = get_unique_path(out_dir / f"{stem}_premiere.xml")
            export_premiere_xml(plan, xml_out, reuse_wav=True)
            created_files.append(xml_out.name)
            output_files.append(str(xml_out))

        _emit(progress_callback, 100, "status_exporting_xml")
        summary = plan["ozet"]
        return {
            "clips": summary["klip_sayisi"],
            "raw_min": f"{summary['ham_sure_dk']:.1f}",
            "cut_min": f"{summary['kaba_kurgu_sure_dk']:.1f}",
            "saved": f"{summary['kazanc_yuzde']:.0f}",
            "files": created_files,
            "output_files": output_files,
            "output_dir": str(out_dir),
        }
    finally:
        if controller is not None:
            set_active_controller(prev_ctrl)


def run_shorts_pipeline(
    video_path: Path,
    config: ShortsConfig,
    controller: ProcessController | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Execute the 3-engine vertical Shorts (Story or Action Montage) generation pipeline."""
    prev_ctrl = get_active_controller()
    if controller is not None:
        set_active_controller(controller)
    try:
        eff_ctrl = controller if controller is not None else prev_ctrl
        check_cancelled("shorts", eff_ctrl)

        out_dir = Path(config.output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        probe = probe_media(video_path)
        tracks = detect_audio_tracks(
            video_path,
            probe["ses_akislari"],
            mic_override=config.mic_track,
            game_override=config.game_track,
            secondary_speech_override=config.secondary_speech_track,
            quick_scan=True,
            duration_sec=float(probe["video"]["sure_sn"]),
        )
        mic_stream_idx = int(tracks["mikrofon_indeks"])
        game_stream_idx = int(tracks["oyun_indeks"])
        raw_sec_idx = tracks.get("ikincil_konusma_indeks")
        sec_stream_idx: int | None = (
            int(raw_sec_idx)
            if raw_sec_idx is not None
            and int(raw_sec_idx) not in (mic_stream_idx, game_stream_idx)
            else None
        )

        tr_cache = build_transcript_cache_path(
            video_path=video_path,
            audio_stream_index=mic_stream_idx,
            language=config.speech_lang,
            model_name=config.model_name,
            initial_prompt=config.initial_prompt,
            secondary_audio_stream_index=sec_stream_idx,
        )

        engine = config.shorts_engine
        style = config.shorts_style
        out_mode = (
            config.shorts_output_mode
            if config.shorts_output_mode in VALID_SHORTS_OUTPUT_MODES
            else "mp4_davinci"
        )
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
            if eff_ctrl is not None:
                eff_ctrl.register_temp_dir(str(tmp_path))
            try:
                if style == "montage":
                    transcript: TranscriptResult | None = None
                    if tr_cache.is_file():
                        cached = TranscriptResult.load_json(tr_cache)
                        if cached.segments or cached.checked_with_retry:
                            transcript = cached
                    if transcript is None and engine != "fast":
                        _emit(progress_callback, 6, "status_extracting_audio")
                        mic_wav = tmp_path / "shorts_mic_16k.wav"
                        if sec_stream_idx is not None:
                            extract_speech_16k_mono_wav(
                                video_path,
                                mic_wav,
                                audio_stream_index=mic_stream_idx,
                                secondary_audio_stream_index=sec_stream_idx,
                            )
                        else:
                            extract_16k_mono_wav(
                                video_path, mic_wav, audio_stream_index=mic_stream_idx
                            )
                        _emit(progress_callback, 14, "status_transcribing")
                        transcript = transcribe_in_subprocess(
                            wav_path=mic_wav,
                            output_json_path=tr_cache,
                            video_name=video_path.name,
                            model_name=config.model_name,
                            device=config.hardware,
                            language=config.speech_lang,
                            initial_prompt=config.initial_prompt,
                            progress_callback=lambda r: _emit(
                                progress_callback,
                                14 + int(round(r * 26)),
                                "status_transcribing",
                            ),
                        )

                    _emit(progress_callback, 42, "status_analyzing_peaks")
                    game_wav = tmp_path / "shorts_game_16k.wav"
                    extract_16k_mono_wav(
                        video_path, game_wav, audio_stream_index=game_stream_idx
                    )
                    game_arr, game_sr = load_wav_as_numpy(game_wav)
                    action_energy = analyze_action_peaks(game_arr, game_sr)

                    _emit(progress_callback, 54, "status_selecting_shorts")
                    vid_info = probe["video"]
                    sequences = build_montage_sequences(
                        video_path=video_path,
                        action_energy=action_energy,
                        transcript=transcript,
                        video_width=int(vid_info.get("genislik") or 1920),
                        video_height=int(vid_info.get("yukseklik") or 1080),
                        duration_sec=float(vid_info.get("sure_sn") or 0.0),
                        target_min_sec=35.0,
                        target_max_sec=50.0,
                        max_montages=3,
                        enable_visual_check=True,
                        game_profile=config.montage_game_profile,
                        progress_callback=lambda r: _emit(
                            progress_callback,
                            54 + int(round(r * 20)),
                            "status_selecting_shorts",
                        ),
                    )
                    check_cancelled("shorts_montage", eff_ctrl)
                    if not sequences:
                        _emit(progress_callback, 100, "status_selecting_shorts")
                        return {"count": 0, "output_dir": str(out_dir)}

                    total = len(sequences)
                    stem = video_path.stem
                    status_step = "status_rendering_short" if want_mp4 else "status_exporting_xml"
                    for idx, seq in enumerate(sequences, start=1):
                        check_cancelled("shorts_render", eff_ctrl)
                        pct = 75 + int(round(((idx - 1) / total) * 24))
                        _emit(
                            progress_callback,
                            pct,
                            status_step,
                            {"current": idx, "total": total} if want_mp4 else {},
                        )
                        out_mp4 = get_unique_path(out_dir / f"{stem}_montage_{idx:02d}.mp4")
                        out_txt = get_unique_path(out_dir / f"{stem}_montage_{idx:02d}.txt")

                        if want_mp4:
                            render_montage_video(
                                source_video=video_path,
                                hits=seq.hits,
                                output_mp4_path=out_mp4,
                                audio_stream_indices=[game_stream_idx, mic_stream_idx],
                                secondary_speech_track=sec_stream_idx,
                                tmp_dir=tmp_path,
                                video_encoder=config.video_encoder,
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
                            labels=config.txt_labels,
                        )
                        created_files.append(out_txt.name)
                        txt_count += 1

                        if want_davinci or want_premiere:
                            nle_plan = build_montage_nle_plan(video_path, seq, tracks)
                            if want_davinci:
                                fcpxml_path = get_unique_path(
                                    out_dir / f"{stem}_montage_{idx:02d}.fcpxml"
                                )
                                export_davinci_fcpxml(
                                    nle_plan,
                                    fcpxml_path,
                                    reuse_wav=True,
                                    vertical_9x16=True,
                                )
                                created_files.append(fcpxml_path.name)
                                xml_count += 1
                            if want_premiere:
                                xml_path = get_unique_path(
                                    out_dir / f"{stem}_montage_{idx:02d}.xml"
                                )
                                export_premiere_xml(
                                    nle_plan,
                                    xml_path,
                                    reuse_wav=True,
                                    vertical_9x16=True,
                                )
                                created_files.append(xml_path.name)
                                xml_count += 1

                    _emit(
                        progress_callback,
                        100,
                        status_step,
                        {"current": total, "total": total} if want_mp4 else {},
                    )
                    return {
                        "count": total,
                        "mp4_count": mp4_count,
                        "xml_count": xml_count,
                        "txt_count": txt_count,
                        "files": created_files,
                        "output_mode": out_mode,
                        "output_dir": str(out_dir),
                    }

                transcript = None
                if tr_cache.is_file():
                    cached = TranscriptResult.load_json(tr_cache)
                    if cached.segments or cached.checked_with_retry:
                        _emit(progress_callback, 45, "status_cache_hit")
                        transcript = cached

                if transcript is None:
                    _emit(progress_callback, 6, "status_extracting_audio")
                    mic_wav = tmp_path / "shorts_mic_16k.wav"
                    if sec_stream_idx is not None:
                        extract_speech_16k_mono_wav(
                            video_path,
                            mic_wav,
                            audio_stream_index=mic_stream_idx,
                            secondary_audio_stream_index=sec_stream_idx,
                        )
                    else:
                        extract_16k_mono_wav(
                            video_path, mic_wav, audio_stream_index=mic_stream_idx
                        )

                    _emit(progress_callback, 14, "status_transcribing")
                    transcript = transcribe_in_subprocess(
                        wav_path=mic_wav,
                        output_json_path=tr_cache,
                        video_name=video_path.name,
                        model_name=config.model_name,
                        device=config.hardware,
                        language=config.speech_lang,
                        initial_prompt=config.initial_prompt,
                        progress_callback=lambda r: _emit(
                            progress_callback,
                            14 + int(round(r * 38)),
                            "status_transcribing",
                        ),
                    )

                def _load_action_energy() -> dict[str, Any] | None:
                    nonlocal action_energy
                    if action_energy is not None:
                        return action_energy
                    _emit(progress_callback, 54, "status_analyzing_peaks")
                    game_wav = tmp_path / "shorts_game_16k.wav"
                    extract_16k_mono_wav(
                        video_path, game_wav, audio_stream_index=game_stream_idx
                    )
                    game_arr, game_sr = load_wav_as_numpy(game_wav)
                    action_energy = analyze_action_peaks(game_arr, game_sr)
                    return action_energy

                if engine == "fast" or not transcript.segments:
                    _load_action_energy()

                fallback_reason_holder: list[str] = []
                _emit(progress_callback, 58, "status_selecting_shorts")
                check_cancelled("shorts_select", eff_ctrl)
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
                        model_name=config.ollama_model,
                        base_url=config.ollama_url,
                        min_duration=35,
                        max_duration=50,
                        progress_callback=lambda r: _emit(
                            progress_callback,
                            58 + int(round(r * 16)),
                            "status_selecting_shorts",
                        ),
                        action_energy_provider=_load_action_energy,
                        on_fallback=fallback_reason_holder.append,
                    )
                elif engine == "gemini":
                    clips = select_clips_gemini(
                        transcript=transcript,
                        api_key=config.gemini_api_key,
                        model_name=config.gemini_model,
                        min_duration=35,
                        max_duration=50,
                        progress_callback=lambda r: _emit(
                            progress_callback,
                            58 + int(round(r * 16)),
                            "status_selecting_shorts",
                        ),
                        action_energy_provider=_load_action_energy,
                        on_fallback=fallback_reason_holder.append,
                    )
                else:
                    clips = select_clips_fast_no_ai(
                        transcript=transcript,
                        action_energy=action_energy,
                        min_duration=35,
                        max_duration=50,
                    )

                check_cancelled("shorts_select", eff_ctrl)
                if not clips:
                    _emit(progress_callback, 100, "status_selecting_shorts")
                    return {
                        "count": 0,
                        "output_dir": str(out_dir),
                        "ai_fallback_reason": (
                            fallback_reason_holder[0] if fallback_reason_holder else ""
                        ),
                    }

                total = len(clips)
                stem = video_path.stem
                status_step = "status_rendering_short" if want_mp4 else "status_exporting_xml"
                for idx, clip in enumerate(clips, start=1):
                    check_cancelled("shorts_render", eff_ctrl)
                    pct = 75 + int(round(((idx - 1) / total) * 24))
                    _emit(
                        progress_callback,
                        pct,
                        status_step,
                        {"current": idx, "total": total} if want_mp4 else {},
                    )

                    out_mp4 = get_unique_path(out_dir / f"{stem}_shorts_{idx:02d}.mp4")
                    out_txt = get_unique_path(out_dir / f"{stem}_shorts_{idx:02d}.txt")

                    reframe_shots = None
                    vid_info = probe["video"]
                    src_w = int(vid_info.get("genislik") or 1920)
                    src_h = int(vid_info.get("yukseklik") or 1080)

                    if config.framing_mode == "split_facecam":
                        reframe_shots = compute_hybrid_split_shots(
                            video_path=video_path,
                            start_sec=clip.start_sec,
                            end_sec=clip.end_sec,
                            src_width=src_w,
                            src_height=src_h,
                        )
                    elif config.framing_mode == "podcast":
                        reframe_shots = compute_reframe_shots(
                            video_path=video_path,
                            start_sec=clip.start_sec,
                            end_sec=clip.end_sec,
                            src_width=src_w,
                            src_height=src_h,
                            framing_mode="podcast",
                        )

                    check_cancelled("shorts_render", eff_ctrl)
                    eff_margin_v = recommended_subtitle_margin_v(
                        reframe_shots, config.subtitle_margin_v
                    )

                    if want_mp4:
                        ass_path = tmp_path / f"sub_clip_{idx:02d}.ass"
                        line_count = generate_ass_subtitles(
                            transcript=transcript,
                            clip_start_sec=clip.start_sec,
                            clip_end_sec=clip.end_sec,
                            ass_path=ass_path,
                            margin_v=eff_margin_v,
                        )
                        render_short_video(
                            source_video=video_path,
                            clip=clip,
                            ass_subtitle_path=ass_path,
                            output_mp4_path=out_mp4,
                            burn_subtitles=line_count > 0,
                            audio_stream_indices=[game_stream_idx, mic_stream_idx],
                            secondary_speech_track=sec_stream_idx,
                            reframe_shots=reframe_shots,
                            video_encoder=config.video_encoder,
                        )
                        created_files.append(out_mp4.name)
                        mp4_count += 1

                    save_short_metadata_txt(
                        clip=clip,
                        txt_path=out_txt,
                        labels=config.txt_labels,
                    )
                    created_files.append(out_txt.name)
                    txt_count += 1

                    if want_davinci or want_premiere:
                        nle_plan = build_short_nle_plan(
                            video_path,
                            clip,
                            tracks,
                            reframe_shots=reframe_shots,
                        )
                        if want_davinci:
                            fcpxml_path = get_unique_path(
                                out_dir / f"{stem}_shorts_{idx:02d}.fcpxml"
                            )
                            export_davinci_fcpxml(
                                nle_plan,
                                fcpxml_path,
                                reuse_wav=True,
                                vertical_9x16=True,
                            )
                            created_files.append(fcpxml_path.name)
                            xml_count += 1
                        if want_premiere:
                            xml_path = get_unique_path(
                                out_dir / f"{stem}_shorts_{idx:02d}.xml"
                            )
                            export_premiere_xml(
                                nle_plan,
                                xml_path,
                                reuse_wav=True,
                                vertical_9x16=True,
                            )
                            created_files.append(xml_path.name)
                            xml_count += 1
            finally:
                if eff_ctrl is not None:
                    eff_ctrl.unregister_temp_dir(str(tmp_path))

        _emit(
            progress_callback,
            100,
            status_step,
            {"current": total, "total": total} if want_mp4 else {},
        )
        return {
            "count": len(clips),
            "mp4_count": mp4_count,
            "xml_count": xml_count,
            "txt_count": txt_count,
            "files": created_files,
            "output_mode": out_mode,
            "output_dir": str(out_dir),
            "ai_fallback_reason": (
                fallback_reason_holder[0] if fallback_reason_holder else ""
            ),
        }
    finally:
        if controller is not None:
            set_active_controller(prev_ctrl)


@dataclass
class AIEditConfig:
    output_dir: Path
    aggressiveness: str = "balanced"  # "light" | "balanced" | "strict"
    output_mode: str = "cut"  # "cut" | "disable"
    edit_note: str = ""
    ai_engine: str = "ollama"  # "ollama" | "gemini"
    ollama_model: str = "qwen2.5:7b"
    gemini_api_key: str = ""
    gemini_model: str = DEFAULT_GEMINI_MODEL
    export_format: str = "davinci"  # "davinci" | "premiere" | "both"
    speech_lang: str = "auto"
    hardware: str = "auto"
    initial_prompt: str = ""
    speech_track: int | None = None
    secondary_speech_track: int | None = None
    game_track: int | None = None
    model_name: str = "large-v3"
    use_cache: bool = True
    ollama_url: str = "http://127.0.0.1:11434"


def run_ai_edit_pipeline(
    video_path: Path,
    config: AIEditConfig,
    controller: ProcessController | None = None,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Execute isolated AI Edit analysis (with subprocess Whisper VRAM isolation),
    windowed LLM drop selection, dedicated plan caching, and NLE XML export.
    """
    prev_ctrl = get_active_controller()
    if controller is not None:
        set_active_controller(controller)
    try:
        eff_ctrl = controller if controller is not None else prev_ctrl
        check_cancelled("ai_edit", eff_ctrl)

        out_dir = Path(config.output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        def _on_stage(ratio: float, stage_key: str) -> None:
            status_map = {
                "extracting_audio": "status_extracting_audio",
                "analyzing_peaks": "status_analyzing_peaks",
                "transcribing": "status_transcribing",
                "cache_hit": "status_cache_hit",
            }
            _emit(
                progress_callback,
                int(round(ratio * 55)),
                status_map.get(stage_key, "status_transcribing"),
            )

        _, analysis_data = analyze_video_for_rough_cut(
            video_path=video_path,
            mic_track=config.speech_track,
            game_track=config.game_track,
            secondary_speech_track=config.secondary_speech_track,
            language=config.speech_lang,
            model_name=config.model_name,
            device=config.hardware,
            initial_prompt=config.initial_prompt,
            use_cache=config.use_cache,
            progress_callback=_on_stage,
            isolate_whisper_subprocess=True,
        )

        check_cancelled("ai_edit", eff_ctrl)
        _emit(progress_callback, 58, "status_ai_selecting")
        blocks = build_ai_edit_blocks(analysis_data)
        spoken_lang = str((analysis_data.get("transkript") or {}).get("dil") or config.speech_lang)

        selection = run_ai_block_selection(
            blocks=blocks,
            engine=config.ai_engine,
            aggressiveness=config.aggressiveness,
            edit_note=config.edit_note,
            ollama_model=config.ollama_model,
            ollama_url=config.ollama_url,
            gemini_api_key=config.gemini_api_key,
            gemini_model=config.gemini_model,
            spoken_lang=spoken_lang,
            progress_callback=lambda r: _emit(
                progress_callback,
                58 + int(round(r * 28)),
                "status_ai_selecting",
            ),
        )

        check_cancelled("ai_edit", eff_ctrl)
        _emit(progress_callback, 88, "status_planning")
        stem = video_path.stem
        plan_path = build_plan_cache_path(video_path, "ai_edit", cache_dir=CACHE_DIR)
        plan = build_ai_edit_plan(
            analysis_data=analysis_data,
            selection=selection,
            output_plan_path=plan_path,
            output_mode=config.output_mode,
            aggressiveness=config.aggressiveness,
            edit_note=config.edit_note,
        )

        _emit(progress_callback, 92, "status_exporting_xml")
        check_cancelled("ai_edit_export", eff_ctrl)
        fmt = config.export_format
        created_files: list[str] = []
        output_files: list[str] = []
        if fmt in {"davinci", "both"}:
            fcpxml_out = get_unique_path(out_dir / f"{stem}_ai_edit.fcpxml")
            export_davinci_fcpxml(plan, fcpxml_out, reuse_wav=True)
            created_files.append(fcpxml_out.name)
            output_files.append(str(fcpxml_out))

        if fmt in {"premiere", "both"}:
            check_cancelled("ai_edit_export", eff_ctrl)
            xml_out = get_unique_path(out_dir / f"{stem}_ai_edit_premiere.xml")
            export_premiere_xml(plan, xml_out, reuse_wav=True)
            created_files.append(xml_out.name)
            output_files.append(str(xml_out))

        _emit(progress_callback, 100, "status_exporting_xml")
        summary = plan["ozet"]
        ai_summary = plan["ai_ozet"]
        return {
            "clips": summary["klip_sayisi"],
            "dropped_blocks": ai_summary["elenen_blok"],
            "kept_blocks": ai_summary["korunan_blok"],
            "raw_min": f"{summary['ham_sure_dk']:.1f}",
            "cut_min": f"{summary['kaba_kurgu_sure_dk']:.1f}",
            "saved": f"{summary['kazanc_yuzde']:.0f}",
            "windows_total": ai_summary["windows_total"],
            "windows_processed": ai_summary["windows_processed"],
            "windows_kept_failsafe": ai_summary["windows_kept_failsafe"],
            "last_error": ai_summary.get("last_error", ""),
            "output_mode": ai_summary["output_mode"],
            "files": created_files,
            "output_files": output_files,
            "output_dir": str(out_dir),
        }
    finally:
        if controller is not None:
            set_active_controller(prev_ctrl)
