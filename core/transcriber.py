"""Shared faster-whisper transcription engine with automatic CUDA float16 / CPU int8 fallback
and isolated subprocess mode to release 100% of GPU VRAM before local LLM inference.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import site
import subprocess
import sys
from typing import Any, Callable
import wave

import numpy as np

from core import CACHE_DIR, SUBPROCESS_FLAGS, ensure_ffmpeg_in_path
from core.cancellation import (
    OperationCancelled,
    check_cancelled,
    get_active_controller,
    terminate_proc_safely,
    wait_proc_cancellable,
)


def register_nvidia_dll_dirs() -> None:
    """Register pip-installed NVIDIA CUDA/cuDNN DLL folders on Windows."""
    if os.name != "nt":
        return

    candidate_roots: list[Path] = [Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"]
    try:
        for sp in site.getsitepackages():
            candidate_roots.append(Path(sp) / "nvidia")
    except Exception:
        pass

    added_paths: list[str] = []
    seen: set[Path] = set()
    current_path = os.environ.get("PATH", "")

    for nvidia_root in candidate_roots:
        if not nvidia_root.is_dir():
            continue
        for bin_dir in nvidia_root.glob("*/bin"):
            if not bin_dir.is_dir():
                continue
            resolved = bin_dir.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(str(resolved))
                except OSError:
                    pass
            resolved_str = str(resolved)
            if resolved_str not in current_path:
                added_paths.append(resolved_str)

    if added_paths:
        os.environ["PATH"] = os.pathsep.join(added_paths) + os.pathsep + current_path


register_nvidia_dll_dirs()


def format_hh_mm_ss(seconds: float) -> str:
    """Convert seconds into HH:MM:SS string."""
    total = max(0, int(round(seconds)))
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


@dataclass
class WordTimestamp:
    word: str
    start: float
    end: float
    probability: float = 0.9

    def to_legacy_dict(self) -> dict[str, Any]:
        return {
            "kelime": self.word,
            "baslangic": self.start,
            "bitis": self.end,
            "olasilik": self.probability,
        }


@dataclass
class TranscriptSegment:
    id: int
    start: float
    end: float
    text: str
    words: list[WordTimestamp] = field(default_factory=list)


@dataclass
class TranscriptResult:
    video_name: str
    duration_sec: float
    language: str
    language_probability: float
    model: str
    device: str
    segments: list[TranscriptSegment] = field(default_factory=list)
    checked_with_retry: bool = False

    def all_words_legacy(self) -> list[dict[str, Any]]:
        words: list[dict[str, Any]] = []
        for seg in self.segments:
            for w in seg.words:
                words.append(w.to_legacy_dict())
        return words

    def segments_legacy(self) -> list[dict[str, Any]]:
        return [
            {
                "id": seg.id,
                "baslangic": seg.start,
                "bitis": seg.end,
                "metin": seg.text,
            }
            for seg in self.segments
        ]

    def format_timestamped_text(
        self,
        start_sec: float = 0.0,
        end_sec: float | None = None,
    ) -> str:
        lines: list[str] = []
        for seg in self.segments:
            if seg.end < start_sec:
                continue
            if end_sec is not None and seg.start > end_sec:
                continue
            s_str = format_hh_mm_ss(seg.start)
            e_str = format_hh_mm_ss(seg.end)
            lines.append(f"[{s_str} - {e_str}] {seg.text}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path) -> None:
        """Persist transcript JSON ONLY when non-empty; never cache 0-segment transcripts."""
        if not self.segments:
            try:
                if path.is_file():
                    path.unlink()
            except OSError:
                pass
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranscriptResult:
        segments: list[TranscriptSegment] = []
        for idx, raw_seg in enumerate(data.get("segments", []), start=1):
            words = [
                WordTimestamp(
                    word=str(w.get("word", w.get("kelime", ""))),
                    start=float(w.get("start", w.get("baslangic", 0.0))),
                    end=float(w.get("end", w.get("bitis", 0.0))),
                    probability=float(w.get("probability", w.get("olasilik", 0.9))),
                )
                for w in raw_seg.get("words", raw_seg.get("kelimeler", []))
            ]
            segments.append(
                TranscriptSegment(
                    id=int(raw_seg.get("id", idx)),
                    start=float(raw_seg.get("start", raw_seg.get("baslangic", 0.0))),
                    end=float(raw_seg.get("end", raw_seg.get("bitis", 0.0))),
                    text=str(raw_seg.get("text", raw_seg.get("metin", ""))),
                    words=words,
                )
            )
        return cls(
            video_name=str(data.get("video_name", data.get("video_adi", ""))),
            duration_sec=float(data.get("duration_sec", data.get("sure_sn", 0.0))),
            language=str(data.get("language", data.get("dil", "auto"))),
            language_probability=float(data.get("language_probability", data.get("dil_olasiligi", 0.0))),
            model=str(data.get("model", "large-v3")),
            device=str(data.get("device", "auto")),
            segments=segments,
            checked_with_retry=bool(data.get("checked_with_retry", False)),
        )

    @classmethod
    def load_json(cls, path: Path) -> TranscriptResult:
        res = cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        if not res.segments:
            res.checked_with_retry = False
            try:
                path.unlink()
            except OSError:
                pass
        return res


def extract_16k_mono_wav(
    video_path: Path,
    wav_path: Path,
    audio_stream_index: int = 0,
) -> Path:
    """Extract selected audio stream from video into a 16kHz mono 16-bit PCM WAV file.
    Uses a pure-ASCII temp directory and stderr log file to prevent Windows emoji/pipe deadlocks.
    """
    import shutil
    import tempfile

    ffmpeg_bin, _ = ensure_ffmpeg_in_path()
    wav_path = wav_path.resolve()
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    ctrl = get_active_controller()
    check_cancelled("extract_audio", ctrl)
    work_dir = Path(tempfile.mkdtemp(prefix="kliptakt_"))
    if ctrl is not None:
        ctrl.register_temp_dir(str(work_dir))
    try:
        temp_wav = work_dir / "audio_16k.wav"
        err_log = work_dir / "ffmpeg_err.log"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-i",
            str(video_path.resolve()),
            "-map",
            f"0:a:{audio_stream_index}",
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(temp_wav),
        ]
        with open(err_log, "wb") as ef:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=ef,
                creationflags=SUBPROCESS_FLAGS,
            )
            if ctrl is not None:
                ctrl.register_proc(proc)
            try:
                ret = wait_proc_cancellable(
                    proc,
                    timeout_sec=900,
                    stage="extract_audio",
                    controller=ctrl,
                )
            except OperationCancelled:
                raise
            except subprocess.TimeoutExpired as exc:
                err_tail = err_log.read_text(encoding="utf-8", errors="replace")[-1200:]
                raise RuntimeError(
                    f"FFmpeg audio extraction timed out ({video_path.name}):\n{err_tail}"
                ) from exc
            finally:
                if ctrl is not None:
                    ctrl.unregister_proc(proc)

        check_cancelled("extract_audio", ctrl)
        if ret != 0 or not temp_wav.is_file():
            err_tail = "\n".join(
                err_log.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
            )
            raise RuntimeError(f"FFmpeg audio extraction failed ({video_path.name}):\n{err_tail}")
        shutil.move(str(temp_wav), str(wav_path))
        return wav_path
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        if ctrl is not None and not work_dir.exists():
            ctrl.unregister_temp_dir(str(work_dir))


def extract_speech_16k_mono_wav(
    video_path: Path,
    wav_path: Path,
    audio_stream_index: int = 0,
    secondary_audio_stream_index: int | None = None,
) -> Path:
    """Extract primary speech track (or Mic + Discord amix when secondary track is set)
    into a 16kHz mono 16-bit PCM WAV for Whisper transcription.
    """
    if (
        secondary_audio_stream_index is None
        or int(secondary_audio_stream_index) == int(audio_stream_index)
    ):
        return extract_16k_mono_wav(
            video_path=video_path,
            wav_path=wav_path,
            audio_stream_index=audio_stream_index,
        )

    import shutil
    import tempfile

    ffmpeg_bin, _ = ensure_ffmpeg_in_path()
    wav_path = wav_path.resolve()
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    ctrl = get_active_controller()
    check_cancelled("extract_audio", ctrl)
    work_dir = Path(tempfile.mkdtemp(prefix="kliptakt_"))
    if ctrl is not None:
        ctrl.register_temp_dir(str(work_dir))
    try:
        temp_wav = work_dir / "speech_mix_16k.wav"
        err_log = work_dir / "ffmpeg_err.log"
        pri_idx = int(audio_stream_index)
        sec_idx = int(secondary_audio_stream_index)
        cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-i",
            str(video_path.resolve()),
            "-filter_complex",
            f"[0:a:{pri_idx}][0:a:{sec_idx}]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[aout]",
            "-map",
            "[aout]",
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(temp_wav),
        ]
        with open(err_log, "wb") as ef:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=ef,
                creationflags=SUBPROCESS_FLAGS,
            )
            if ctrl is not None:
                ctrl.register_proc(proc)
            try:
                ret = wait_proc_cancellable(
                    proc,
                    timeout_sec=900,
                    stage="extract_audio",
                    controller=ctrl,
                )
            except OperationCancelled:
                raise
            except subprocess.TimeoutExpired as exc:
                err_tail = err_log.read_text(encoding="utf-8", errors="replace")[-1200:]
                raise RuntimeError(
                    f"FFmpeg dual-speech extraction timed out ({video_path.name}):\n{err_tail}"
                ) from exc
            finally:
                if ctrl is not None:
                    ctrl.unregister_proc(proc)

        check_cancelled("extract_audio", ctrl)
        if ret != 0 or not temp_wav.is_file():
            err_tail = "\n".join(
                err_log.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
            )
            raise RuntimeError(
                f"FFmpeg dual-speech extraction failed ({video_path.name}):\n{err_tail}"
            )
        shutil.move(str(temp_wav), str(wav_path))
        return wav_path
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        if ctrl is not None and not work_dir.exists():
            ctrl.unregister_temp_dir(str(work_dir))


def load_wav_as_numpy(wav_path: Path) -> tuple[np.ndarray, int]:
    """Read 16kHz mono 16-bit PCM WAV directly into float32 NumPy array (bypasses PyAV)."""
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        raw_bytes = wf.readframes(wf.getnframes())
    audio_f32 = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    return audio_f32, sample_rate


def resolve_whisper_device(requested_device: str = "auto") -> tuple[str, str]:
    """Determine optimal device and compute_type (CUDA float16 if available, else CPU int8)."""
    import ctranslate2

    req = (requested_device or "auto").strip().lower()
    has_cuda = False
    try:
        has_cuda = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        has_cuda = False

    if req == "cpu":
        return "cpu", "int8"
    if req == "cuda":
        if has_cuda:
            return "cuda", "float16"
        return "cpu", "int8"
    return ("cuda", "float16") if has_cuda else ("cpu", "int8")


def build_transcript_cache_path(
    video_path: Path,
    audio_stream_index: int = 0,
    language: str = "auto",
    model_name: str = "large-v3",
    initial_prompt: str = "",
    secondary_audio_stream_index: int | None = None,
) -> Path:
    """Compute a deterministic cache file path invalidated if file mtime/size/params change.
    When a secondary speech track (e.g. Discord) is provided, encodes both tracks sorted (e.g. t1_t3)
    so single-mic and mic+discord caches never overwrite each other.
    """
    resolved = video_path.resolve()
    stat = resolved.stat()
    if (
        secondary_audio_stream_index is not None
        and int(secondary_audio_stream_index) != int(audio_stream_index)
    ):
        t_a, t_b = sorted((int(audio_stream_index) + 1, int(secondary_audio_stream_index) + 1))
        track_token = f"t{t_a}_t{t_b}"
    else:
        track_token = str(audio_stream_index)
    key_raw = (
        f"{resolved}|{stat.st_size}|{stat.st_mtime_ns}|"
        f"track={track_token}|lang={language}|model={model_name}|prompt={initial_prompt.strip()}"
    )
    digest = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:14]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"transcript_{digest}.json"


def detect_language_multiwindow(
    model: Any,
    audio_array: np.ndarray,
    sample_rate: int = 16000,
) -> str | None:
    """Vote spoken language across up to 3 active-speech 30s windows (early/mid/late thirds).
    Prevents silent/humming intros from tricking faster-whisper's default first-30s auto-detect.
    """
    if not hasattr(model, "detect_language") or len(audio_array) == 0:
        return None

    win_samples = 30 * sample_rate
    total_len = len(audio_array)
    chunks: list[np.ndarray] = []

    if total_len <= win_samples:
        chunks.append(audio_array)
    else:
        sub_len = max(sample_rate, 5 * sample_rate)
        for third_idx in range(3):
            t_start = (total_len * third_idx) // 3
            t_end = (total_len * (third_idx + 1)) // 3
            if t_end <= t_start:
                continue
            best_pos = -1
            best_rms = 0.0
            for pos in range(t_start, max(t_start + 1, t_end - sub_len + 1), sub_len):
                seg = audio_array[pos : min(t_end, pos + sub_len)]
                if seg.size == 0:
                    continue
                rms = float(np.sqrt(np.mean(seg * seg)))
                if rms > best_rms:
                    best_rms = rms
                    best_pos = pos
            if best_pos < 0 or best_rms < 1e-3:
                continue
            center = best_pos + sub_len // 2
            c_start = max(0, min(total_len - win_samples, center - win_samples // 2))
            chunks.append(audio_array[c_start : c_start + win_samples])

    if not chunks:
        return None

    scores: dict[str, float] = {}
    for chunk in chunks:
        try:
            res = model.detect_language(chunk)
        except Exception:
            continue
        if isinstance(res, tuple) and len(res) >= 2:
            lang = str(res[0] or "").strip().lower()
            try:
                prob = float(res[1])
            except (TypeError, ValueError):
                prob = 0.0
            if lang and prob > 0.0:
                scores[lang] = scores.get(lang, 0.0) + prob

    if not scores:
        return None
    return max(scores.items(), key=lambda item: item[1])[0]


class WhisperTranscriber:
    """Shared faster-whisper wrapper with automatic runtime fallback from CUDA float16 to CPU int8."""

    def __init__(self, model_name: str = "large-v3", device: str = "auto") -> None:
        self.model_name = model_name
        self.device, self.compute_type = resolve_whisper_device(device)
        self._model: Any = None

    def _get_model(self) -> Any:
        from faster_whisper import WhisperModel

        if self._model is None:
            try:
                self._model = WhisperModel(
                    self.model_name,
                    device=self.device,
                    compute_type=self.compute_type,
                )
            except Exception:
                if self.device == "cuda":
                    self.device = "cpu"
                    self.compute_type = "int8"
                    self._model = WhisperModel(
                        self.model_name,
                        device="cpu",
                        compute_type="int8",
                    )
                else:
                    raise
        return self._model

    def transcribe_numpy(
        self,
        audio_array: np.ndarray,
        video_name: str,
        language: str = "auto",
        initial_prompt: str = "",
        progress_callback: Callable[[float], None] | None = None,
    ) -> TranscriptResult:
        lang_arg = None if not language or language.lower() == "auto" else language.lower()
        prompt_arg = initial_prompt.strip() or None
        total_duration = max(0.1, len(audio_array) / 16000.0)
        if len(audio_array) > 0:
            abs_audio = np.abs(audio_array)
            peak = float(np.max(abs_audio))
            p995 = float(np.percentile(abs_audio, 99.5))
        else:
            peak = 0.0
            p995 = 0.0
        if 1e-4 < p995 < 0.45:
            gain = min(12.0, 0.70 / p995)
            audio_work = np.clip(audio_array * gain, -1.0, 1.0).astype(np.float32)
        else:
            audio_work = audio_array

        def _run_once(
            vad_threshold: float = 0.35,
            min_silence_ms: int = 400,
        ) -> tuple[list[TranscriptSegment], Any]:
            check_cancelled("transcribe")
            model = self._get_model()
            eff_lang = lang_arg
            if eff_lang is None and len(audio_work) > 35 * 16000:
                voted_lang = detect_language_multiwindow(model, audio_work)
                if voted_lang:
                    eff_lang = voted_lang
            seg_iter, info = model.transcribe(
                audio_work,
                language=eff_lang,
                task="transcribe",
                initial_prompt=prompt_arg,
                word_timestamps=True,
                vad_filter=True,
                vad_parameters={
                    "min_silence_duration_ms": min_silence_ms,
                    "speech_pad_ms": 200,
                    "threshold": vad_threshold,
                },
            )
            collected: list[TranscriptSegment] = []
            for idx, seg in enumerate(seg_iter, start=1):
                check_cancelled("transcribe")
                text = seg.text.strip()
                if not text:
                    continue
                words: list[WordTimestamp] = []
                if seg.words:
                    for w in seg.words:
                        wt = w.word.strip()
                        if wt:
                            words.append(
                                WordTimestamp(
                                    word=wt,
                                    start=round(float(w.start), 3),
                                    end=round(float(w.end), 3),
                                    probability=round(float(getattr(w, "probability", 0.9)), 4),
                                )
                            )
                collected.append(
                    TranscriptSegment(
                        id=idx,
                        start=round(float(seg.start), 3),
                        end=round(float(seg.end), 3),
                        text=text,
                        words=words,
                    )
                )
                if progress_callback is not None:
                    ratio = min(1.0, max(0.0, float(seg.end) / total_duration))
                    progress_callback(ratio)
            return collected, info

        def _run_with_retry() -> tuple[list[TranscriptSegment], Any]:
            segs, inf = _run_once(vad_threshold=0.35, min_silence_ms=400)
            if not segs and peak > 1e-3:
                segs, inf = _run_once(vad_threshold=0.20, min_silence_ms=300)
            return segs, inf

        try:
            segments, info = _run_with_retry()
        except OperationCancelled:
            raise
        except RuntimeError:
            if self.device == "cuda":
                self._model = None
                self.device = "cpu"
                self.compute_type = "int8"
                segments, info = _run_with_retry()
            else:
                raise

        if progress_callback is not None:
            progress_callback(1.0)

        detected_lang = getattr(info, "language", None) or (lang_arg or "en")
        lang_prob = round(float(getattr(info, "language_probability", 0.0)), 4)
        duration = round(float(getattr(info, "duration", total_duration)), 3)

        return TranscriptResult(
            video_name=video_name,
            duration_sec=duration,
            language=detected_lang,
            language_probability=lang_prob,
            model=self.model_name,
            device=self.device,
            segments=segments,
            checked_with_retry=True,
        )


def transcribe_in_subprocess(
    wav_path: Path,
    output_json_path: Path,
    video_name: str,
    model_name: str = "large-v3",
    device: str = "auto",
    language: str = "auto",
    initial_prompt: str = "",
    progress_callback: Callable[[float], None] | None = None,
) -> TranscriptResult:
    """Run faster-whisper inside an isolated child Python process and terminate it upon completion.
    Guarantees 100% of CUDA VRAM is released before launching local Ollama LLM on 4-6 GB GPUs.
    Only persists `output_json_path` cache when at least 1 speech segment was transcribed.
    """
    import shutil
    import tempfile

    project_root = Path(__file__).resolve().parent.parent
    python_exe = Path(sys.executable)
    if python_exe.name.lower() == "pythonw.exe":
        console_candidate = python_exe.with_name("python.exe")
        if console_candidate.is_file():
            python_exe = console_candidate

    ctrl = get_active_controller()
    check_cancelled("transcribe_subprocess", ctrl)
    ipc_dir = Path(tempfile.mkdtemp(prefix="kliptakt_tr_"))
    if ctrl is not None:
        ctrl.register_temp_dir(str(ipc_dir))
    ipc_json = ipc_dir / "transcript_ipc.json"
    proc: subprocess.Popen | None = None
    try:
        cmd = [
            str(python_exe),
            "-m",
            "core.transcriber",
            "--wav",
            str(wav_path.resolve()),
            "--output",
            str(ipc_json),
            "--video-name",
            video_name,
            "--model",
            model_name,
            "--device",
            device,
            "--language",
            language,
            "--raw-ipc",
        ]
        if initial_prompt.strip():
            cmd.extend(["--initial-prompt", initial_prompt.strip()])

        proc = subprocess.Popen(
            cmd,
            cwd=str(project_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=SUBPROCESS_FLAGS,
        )
        if ctrl is not None:
            ctrl.register_proc(proc)

        assert proc.stdout is not None
        for line in proc.stdout:
            if ctrl is not None and ctrl.is_cancelled:
                terminate_proc_safely(proc, grace_sec=2.0)
                ctrl.check_cancelled("transcribe_subprocess")
            clean = line.strip()
            if clean.startswith("PROGRESS:") and progress_callback is not None:
                try:
                    val = float(clean.split(":", 1)[1])
                    progress_callback(min(1.0, max(0.0, val)))
                except ValueError:
                    pass

        check_cancelled("transcribe_subprocess", ctrl)
        stderr_text = proc.stderr.read() if proc.stderr is not None else ""
        ret = wait_proc_cancellable(proc, stage="transcribe_subprocess", controller=ctrl)
        if ret != 0 or not ipc_json.is_file():
            raise RuntimeError(f"Whisper subprocess failed (exit {ret}):\n{stderr_text[-1200:]}")

        result = TranscriptResult.from_dict(json.loads(ipc_json.read_text(encoding="utf-8")))
        check_cancelled("transcribe_subprocess", ctrl)
        result.save_json(output_json_path)
        return result
    finally:
        if proc is not None and ctrl is not None:
            ctrl.unregister_proc(proc)
        shutil.rmtree(ipc_dir, ignore_errors=True)
        if ctrl is not None and not ipc_dir.exists():
            ctrl.unregister_temp_dir(str(ipc_dir))


def _cli_main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

    parser = argparse.ArgumentParser(description="Isolated faster-whisper worker subprocess.")
    parser.add_argument("--wav", required=True, help="Input 16kHz mono WAV path")
    parser.add_argument("--output", required=True, help="Output transcript JSON path")
    parser.add_argument("--video-name", required=True, help="Original video filename")
    parser.add_argument("--model", default="large-v3", help="Whisper model size")
    parser.add_argument("--device", default="auto", help="auto, cuda, or cpu")
    parser.add_argument("--language", default="auto", help="Language code or auto")
    parser.add_argument("--initial-prompt", default="", help="Optional domain terms")
    parser.add_argument("--raw-ipc", action="store_true", help="Write raw IPC JSON even if empty")
    args = parser.parse_args()

    audio_array, _ = load_wav_as_numpy(Path(args.wav))
    engine = WhisperTranscriber(model_name=args.model, device=args.device)

    def _emit_progress(ratio: float) -> None:
        print(f"PROGRESS:{ratio:.4f}", flush=True)

    result = engine.transcribe_numpy(
        audio_array=audio_array,
        video_name=args.video_name,
        language=args.language,
        initial_prompt=args.initial_prompt,
        progress_callback=_emit_progress,
    )
    out_path = Path(args.output)
    if args.raw_ipc:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    else:
        result.save_json(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
