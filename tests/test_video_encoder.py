from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from core import logging_utils as log_utils
from core.cancellation import OperationCancelled, ProcessController, set_active_controller
from core.shorts_ai import SelectedShortClip
from core.shorts_render import (
    CPU_ENCODER,
    build_video_encoder_args,
    render_montage_video,
    render_short_video,
    reset_video_encoder_cache,
    resolve_shorts_video_encoder,
)


def _mock_probe_runner(available: set[str], calls: list[str]):
    def _fake_run(cmd, **kwargs):
        enc = cmd[cmd.index("-c:v") + 1]
        calls.append(enc)
        return SimpleNamespace(returncode=0 if enc in available else 1)

    return _fake_run


def test_hardware_encoder_probe_priority_order(tmp_path: Path) -> None:
    tmp_log = tmp_path / "klipTakt.log"

    with mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log):
        # 1) NVENC available -> picks h264_nvenc immediately
        reset_video_encoder_cache()
        calls: list[str] = []
        with mock.patch(
            "core.shorts_render.subprocess.run",
            side_effect=_mock_probe_runner({"h264_nvenc", "h264_amf", "h264_qsv"}, calls),
        ):
            assert resolve_shorts_video_encoder("auto", ffmpeg_bin="ffmpeg") == "h264_nvenc"
        assert calls == ["h264_nvenc"]

        # 2) Only AMF + QSV available -> probes nvenc (fail), then picks h264_amf
        reset_video_encoder_cache()
        calls = []
        with mock.patch(
            "core.shorts_render.subprocess.run",
            side_effect=_mock_probe_runner({"h264_amf", "h264_qsv"}, calls),
        ):
            assert resolve_shorts_video_encoder("auto", ffmpeg_bin="ffmpeg") == "h264_amf"
        assert calls == ["h264_nvenc", "h264_amf"]

        # 3) Only QSV available -> picks h264_qsv
        reset_video_encoder_cache()
        calls = []
        with mock.patch(
            "core.shorts_render.subprocess.run",
            side_effect=_mock_probe_runner({"h264_qsv"}, calls),
        ):
            assert resolve_shorts_video_encoder("auto", ffmpeg_bin="ffmpeg") == "h264_qsv"
        assert calls == ["h264_nvenc", "h264_amf", "h264_qsv"]

        # 4) No GPU encoder works -> falls back to libx264
        reset_video_encoder_cache()
        calls = []
        with mock.patch(
            "core.shorts_render.subprocess.run",
            side_effect=_mock_probe_runner(set(), calls),
        ):
            assert resolve_shorts_video_encoder("auto", ffmpeg_bin="ffmpeg") == CPU_ENCODER
        assert calls == ["h264_nvenc", "h264_amf", "h264_qsv"]

    reset_video_encoder_cache()


def test_hardware_encoder_probe_session_cache(tmp_path: Path) -> None:
    tmp_log = tmp_path / "klipTakt.log"
    reset_video_encoder_cache()
    calls: list[str] = []

    try:
        with (
            mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
            mock.patch(
                "core.shorts_render.subprocess.run",
                side_effect=_mock_probe_runner({"h264_nvenc"}, calls),
            ),
        ):
            first = resolve_shorts_video_encoder("auto", ffmpeg_bin="ffmpeg")
            second = resolve_shorts_video_encoder("auto", ffmpeg_bin="ffmpeg")
            third = resolve_shorts_video_encoder("auto", ffmpeg_bin="ffmpeg")

        assert first == second == third == "h264_nvenc"
        # Probe subprocess ran only once across all 3 calls
        assert calls == ["h264_nvenc"]
        assert "Shorts video kodlayıcı: h264_nvenc (GPU)" in tmp_log.read_text(encoding="utf-8")
    finally:
        reset_video_encoder_cache()


def test_encoder_specific_ffmpeg_args_no_crf_leak_in_gpu_modes(tmp_path: Path) -> None:
    nv_args = build_video_encoder_args("h264_nvenc")
    assert nv_args[:2] == ["-c:v", "h264_nvenc"]
    assert "-cq" in nv_args and "-crf" not in nv_args and "yuv420p" in nv_args

    amf_args = build_video_encoder_args("h264_amf")
    assert amf_args[:2] == ["-c:v", "h264_amf"]
    assert "-qp_i" in amf_args and "-crf" not in amf_args and "yuv420p" in amf_args

    qsv_args = build_video_encoder_args("h264_qsv")
    assert qsv_args[:2] == ["-c:v", "h264_qsv"]
    assert "-global_quality" in qsv_args and "-crf" not in qsv_args and "yuv420p" in qsv_args

    cpu_args = build_video_encoder_args("libx264")
    assert cpu_args[:2] == ["-c:v", "libx264"]
    assert "-crf" in cpu_args and "yuv420p" in cpu_args

    # Also verify full render_short_video command preserves +faststart and omits -crf on GPU
    src = tmp_path / "src.mp4"
    src.write_bytes(b"v")
    clip = SelectedShortClip("00:00:00", "00:00:10", 0.0, 10.0, "T", "D", "R")
    captured: list[list[str]] = []

    def _fake_ffmpeg(cmd, work_dir, label, cwd=None, timeout_sec=1800):
        captured.append(list(cmd))
        (work_dir / "out_final.mp4").write_bytes(b"mp4")

    for gpu_enc in ("h264_nvenc", "h264_amf", "h264_qsv"):
        reset_video_encoder_cache()
        with (
            mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_path / "klipTakt.log"),
            mock.patch("core.shorts_render.ensure_ffmpeg_in_path", return_value=("ffmpeg", "ffprobe")),
            mock.patch("core.shorts_render.resolve_shorts_video_encoder", return_value=gpu_enc),
            mock.patch("core.shorts_render._run_ffmpeg_safe", side_effect=_fake_ffmpeg),
        ):
            render_short_video(
                source_video=src,
                clip=clip,
                ass_subtitle_path=tmp_path / "none.ass",
                output_mp4_path=tmp_path / f"out_{gpu_enc}.mp4",
                burn_subtitles=False,
                audio_stream_indices=[0],
            )
        cmd = captured[-1]
        assert cmd[cmd.index("-c:v") + 1] == gpu_enc
        assert "-crf" not in cmd
        assert "+faststart" in cmd

    reset_video_encoder_cache()


def test_cpu_mode_skips_gpu_probe_completely(tmp_path: Path) -> None:
    tmp_log = tmp_path / "klipTakt.log"
    src = tmp_path / "src.mp4"
    src.write_bytes(b"v")
    clip = SelectedShortClip("00:00:00", "00:00:10", 0.0, 10.0, "T", "D", "R")
    captured: list[list[str]] = []

    def _fake_ffmpeg(cmd, work_dir, label, cwd=None, timeout_sec=1800):
        captured.append(list(cmd))
        (work_dir / "out_final.mp4").write_bytes(b"mp4")

    reset_video_encoder_cache()
    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch("core.shorts_render.ensure_ffmpeg_in_path", return_value=("ffmpeg", "ffprobe")),
        mock.patch("core.shorts_render.subprocess.run") as mock_probe_subproc,
        mock.patch("core.shorts_render._run_ffmpeg_safe", side_effect=_fake_ffmpeg),
    ):
        render_short_video(
            source_video=src,
            clip=clip,
            ass_subtitle_path=tmp_path / "none.ass",
            output_mp4_path=tmp_path / "out_cpu.mp4",
            burn_subtitles=False,
            audio_stream_indices=[0],
            video_encoder="cpu",
        )

    assert mock_probe_subproc.call_count == 0
    cmd = captured[0]
    assert cmd[cmd.index("-c:v") + 1] == "libx264"
    assert "-crf" in cmd


def test_runtime_gpu_failure_retries_cpu_once_but_never_on_cancel(tmp_path: Path) -> None:
    tmp_log = tmp_path / "klipTakt.log"
    src = tmp_path / "src.mp4"
    src.write_bytes(b"v")
    clip = SelectedShortClip("00:00:00", "00:00:10", 0.0, 10.0, "T", "D", "R")

    # 1) Runtime GPU error (non-cancelled) -> logs fallback & retries once with libx264
    attempted_encoders: list[str] = []

    def _gpu_fails_cpu_succeeds(cmd, work_dir, label, cwd=None, timeout_sec=1800):
        enc = cmd[cmd.index("-c:v") + 1]
        attempted_encoders.append(enc)
        if enc != "libx264":
            raise RuntimeError(f"FFmpeg failed (exit 1): {enc} session error")
        (work_dir / "out_final.mp4").write_bytes(b"mp4")

    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch("core.shorts_render.ensure_ffmpeg_in_path", return_value=("ffmpeg", "ffprobe")),
        mock.patch("core.shorts_render.resolve_shorts_video_encoder", return_value="h264_nvenc"),
        mock.patch("core.shorts_render._run_ffmpeg_safe", side_effect=_gpu_fails_cpu_succeeds),
    ):
        out_path = render_short_video(
            source_video=src,
            clip=clip,
            ass_subtitle_path=tmp_path / "none.ass",
            output_mp4_path=tmp_path / "out_fb.mp4",
            burn_subtitles=False,
            audio_stream_indices=[0],
        )

    assert out_path.is_file()
    assert attempted_encoders == ["h264_nvenc", "libx264"]
    assert "shorts_encoder_fallback from=h264_nvenc to=libx264" in tmp_log.read_text(encoding="utf-8")

    # Also verify montage runtime fallback from GPU to CPU
    montage_attempts: list[str] = []
    hit = SimpleNamespace(start_sec=0.0, end_sec=3.0)

    def _montage_gpu_fails_cpu_succeeds(cmd, work_dir, label, cwd=None, timeout_sec=1800):
        if "-c:v" in cmd:
            enc = cmd[cmd.index("-c:v") + 1]
            montage_attempts.append(enc)
            if enc != "libx264":
                raise RuntimeError("GPU segment encode error")
            (work_dir / label).write_bytes(b"seg")
        else:
            (work_dir / "out_final.mp4").write_bytes(b"mp4")

    with (
        mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
        mock.patch("core.shorts_render.ensure_ffmpeg_in_path", return_value=("ffmpeg", "ffprobe")),
        mock.patch("core.shorts_render.resolve_shorts_video_encoder", return_value="h264_amf"),
        mock.patch("core.shorts_render._run_ffmpeg_safe", side_effect=_montage_gpu_fails_cpu_succeeds),
    ):
        m_out = render_montage_video(
            source_video=src,
            hits=[hit],
            output_mp4_path=tmp_path / "montage_fb.mp4",
            audio_stream_indices=[0],
        )
    assert m_out.is_file()
    assert montage_attempts == ["h264_amf", "libx264"]

    # 2) Cancelled during GPU render -> MUST NOT retry on CPU
    ctrl = ProcessController()
    cancel_attempts: list[str] = []

    def _cancel_during_gpu(cmd, work_dir, label, cwd=None, timeout_sec=1800):
        enc = cmd[cmd.index("-c:v") + 1]
        cancel_attempts.append(enc)
        ctrl.cancel(stage="shorts_render")
        raise RuntimeError("FFmpeg terminated by user cancel")

    set_active_controller(ctrl)
    try:
        with (
            mock.patch.object(log_utils, "DIAG_LOG_PATH", tmp_log),
            mock.patch("core.shorts_render.ensure_ffmpeg_in_path", return_value=("ffmpeg", "ffprobe")),
            mock.patch("core.shorts_render.resolve_shorts_video_encoder", return_value="h264_nvenc"),
            mock.patch("core.shorts_render._run_ffmpeg_safe", side_effect=_cancel_during_gpu),
            pytest.raises(OperationCancelled),
        ):
            render_short_video(
                source_video=src,
                clip=clip,
                ass_subtitle_path=tmp_path / "none.ass",
                output_mp4_path=tmp_path / "out_cancel.mp4",
                burn_subtitles=False,
                audio_stream_indices=[0],
            )
    finally:
        set_active_controller(None)

    assert cancel_attempts == ["h264_nvenc"]
