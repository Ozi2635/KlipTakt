"""Rough cut planner with cached JSON analysis.
Changing cut profiles or advanced parameters regenerates the timeline plan in <1 second
without re-running FFmpeg extraction or faster-whisper transcription.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile
from typing import Any, Callable

from core import CACHE_DIR, SUBPROCESS_FLAGS, ensure_ffmpeg_in_path
from core.cancellation import (
    OperationCancelled,
    check_cancelled,
    get_active_controller,
    wait_proc_cancellable,
)
from core.audio_analyzer import (
    analyze_action_peaks,
    analyze_mic_silences,
    detect_audio_tracks,
    merge_speech_activity_union,
    probe_media,
)
from core.logging_utils import append_diag_log
from core.transcriber import (
    TranscriptResult,
    WhisperTranscriber,
    build_transcript_cache_path,
    load_wav_as_numpy,
    transcribe_in_subprocess,
)


logger = logging.getLogger(__name__)

DEFAULT_REACTION_SILENCE_THRESHOLD_SEC: float = 8.0
DEFAULT_REACTION_PREROLL_SEC: float = 4.0


@dataclass(frozen=True)
class CutProfile:
    key: str
    pad_start: float
    pad_end: float
    max_silence: float
    merge_gap: float
    action_pre: float
    action_post: float
    control_max_duration: float
    focus_back: float = 0.0
    reaction_silence_threshold_sec: float = DEFAULT_REACTION_SILENCE_THRESHOLD_SEC
    reaction_preroll_sec: float = DEFAULT_REACTION_PREROLL_SEC


CUT_PROFILES: dict[str, CutProfile] = {
    "tight": CutProfile(
        key="tight",
        pad_start=0.45,
        pad_end=0.55,
        max_silence=1.5,
        merge_gap=2.0,
        action_pre=5.5,
        action_post=2.5,
        control_max_duration=45.0,
        focus_back=0.0,
        reaction_silence_threshold_sec=8.0,
        reaction_preroll_sec=3.0,
    ),
    "balanced": CutProfile(
        key="balanced",
        pad_start=0.55,
        pad_end=0.65,
        max_silence=4.0,
        merge_gap=3.5,
        action_pre=5.5,
        action_post=2.5,
        control_max_duration=65.0,
        focus_back=0.0,
        reaction_silence_threshold_sec=8.0,
        reaction_preroll_sec=4.0,
    ),
    "relaxed": CutProfile(
        key="relaxed",
        pad_start=0.65,
        pad_end=0.75,
        max_silence=5.5,
        merge_gap=5.0,
        action_pre=5.5,
        action_post=2.5,
        control_max_duration=90.0,
        focus_back=0.0,
        reaction_silence_threshold_sec=8.0,
        reaction_preroll_sec=4.5,
    ),
}


@dataclass(frozen=True)
class RoughCutCandidateSegment:
    """Pre-merge Rough Cut segment (speech or game action) in local [0, clip_duration] coordinates."""

    start_sec: float
    end_sec: float
    kind: str = "speech"  # "speech" | "action"
    raw_start_sec: float | None = None
    raw_end_sec: float | None = None

    @property
    def eff_raw_start(self) -> float:
        return float(self.raw_start_sec) if self.raw_start_sec is not None else float(self.start_sec)

    @property
    def eff_raw_end(self) -> float:
        return float(self.raw_end_sec) if self.raw_end_sec is not None else float(self.end_sec)


@dataclass(frozen=True)
class ReactionPrerollResult:
    """Deterministic output and telemetry of apply_reaction_preroll."""

    intervals: list[tuple[float, float]]
    triggered_count: int
    rescued_sec: float
    trigger_speech_starts: list[float]


def resolve_profile_reaction_params(
    profile_key: str | None = None,
    custom_params: dict[str, float] | None = None,
) -> tuple[float, float]:
    """Return (reaction_silence_threshold_sec, reaction_preroll_sec) for a profile or standalone default."""
    overrides = custom_params or {}
    if profile_key and profile_key in CUT_PROFILES:
        prof = CUT_PROFILES[profile_key]
        def_thresh = prof.reaction_silence_threshold_sec
        def_preroll = prof.reaction_preroll_sec
    else:
        def_thresh = DEFAULT_REACTION_SILENCE_THRESHOLD_SEC
        def_preroll = DEFAULT_REACTION_PREROLL_SEC

    thresh = max(0.0, float(overrides.get("reaction_silence_threshold_sec", def_thresh)))
    preroll = max(0.0, float(overrides.get("reaction_preroll_sec", def_preroll)))
    return thresh, preroll


def _coerce_candidate_segment(
    item: RoughCutCandidateSegment | Sequence[Any],
) -> RoughCutCandidateSegment:
    if isinstance(item, RoughCutCandidateSegment):
        return item
    seq = list(item)
    if len(seq) < 2:
        raise ValueError(f"Expected at least (start, end), got {item!r}")
    kind = str(seq[2]) if len(seq) >= 3 else "speech"
    raw_s = float(seq[3]) if len(seq) >= 4 and seq[3] is not None else None
    raw_e = float(seq[4]) if len(seq) >= 5 and seq[4] is not None else None
    return RoughCutCandidateSegment(
        start_sec=float(seq[0]),
        end_sec=float(seq[1]),
        kind=kind,
        raw_start_sec=raw_s,
        raw_end_sec=raw_e,
    )


def apply_reaction_preroll(
    segments: Sequence[RoughCutCandidateSegment | Sequence[Any]],
    reaction_silence_threshold_sec: float = DEFAULT_REACTION_SILENCE_THRESHOLD_SEC,
    reaction_preroll_sec: float = DEFAULT_REACTION_PREROLL_SEC,
    min_bound_sec: float = 0.0,
    max_bound_sec: float | None = None,
) -> ReactionPrerollResult:
    """Extend speech segments preceded by >= `reaction_silence_threshold_sec` of unkept silence
    backward by `reaction_preroll_sec` (rescuing silent focus/aiming/bomb-dive moments).

    Guarantees:
    - Record-start guard: never triggers on the first speech segment when `prev_kept_end is None`.
    - Bounds & overlap safety: `new_start = max(0.0, min_bound_sec, prev_kept_end, raw_speech_start - reaction_preroll_sec)`.
    - Action priority: if a prior game-action block ended < threshold before speech, gap < threshold so no redundant extension occurs.
    - Strictly valid intervals (`lo <= start < end <= hi`), isolated to local clip bounds.
    """
    lo_bound = max(0.0, float(min_bound_sec))
    hi_bound = float(max_bound_sec) if max_bound_sec is not None else None
    thresh = max(0.0, float(reaction_silence_threshold_sec))
    preroll = max(0.0, float(reaction_preroll_sec))

    normalized: list[RoughCutCandidateSegment] = []
    for raw_item in segments:
        seg = _coerce_candidate_segment(raw_item)
        s_val = max(lo_bound, float(seg.start_sec))
        e_val = min(hi_bound, float(seg.end_sec)) if hi_bound is not None else float(seg.end_sec)
        if e_val <= s_val:
            continue
        rs_val = max(lo_bound, seg.eff_raw_start)
        re_val = max(rs_val, seg.eff_raw_end)
        if hi_bound is not None:
            rs_val = min(hi_bound, rs_val)
            re_val = min(hi_bound, max(rs_val, re_val))
        normalized.append(
            RoughCutCandidateSegment(
                start_sec=s_val,
                end_sec=e_val,
                kind=seg.kind,
                raw_start_sec=rs_val,
                raw_end_sec=re_val,
            )
        )

    if not normalized:
        return ReactionPrerollResult(
            intervals=[],
            triggered_count=0,
            rescued_sec=0.0,
            trigger_speech_starts=[],
        )

    normalized.sort(
        key=lambda s: (
            s.eff_raw_start if s.kind == "speech" else s.start_sec,
            s.start_sec,
            s.end_sec,
        )
    )

    out_intervals: list[tuple[float, float]] = []
    triggered_count = 0
    rescued_sec = 0.0
    trigger_starts: list[float] = []

    prev_kept_end: float | None = None
    prev_silence_ref_end: float | None = None

    for seg in normalized:
        final_s = seg.start_sec
        final_e = seg.end_sec

        if (
            seg.kind == "speech"
            and preroll > 0.0
            and prev_kept_end is not None
            and prev_silence_ref_end is not None
        ):
            raw_speech_start = seg.eff_raw_start
            silence_gap = raw_speech_start - prev_silence_ref_end
            if silence_gap >= thresh - 1e-9:
                new_start = max(
                    0.0,
                    lo_bound,
                    prev_kept_end,
                    raw_speech_start - preroll,
                )
                if new_start < final_s - 1e-6 and new_start < final_e:
                    rescued_sec += final_s - new_start
                    final_s = new_start
                    triggered_count += 1
                    trigger_starts.append(round(raw_speech_start, 3))

        prev_kept_end = final_e if prev_kept_end is None else max(prev_kept_end, final_e)
        ref_end = seg.eff_raw_end if seg.kind == "speech" else final_e
        prev_silence_ref_end = (
            ref_end if prev_silence_ref_end is None else max(prev_silence_ref_end, ref_end)
        )
        out_intervals.append((round(final_s, 4), round(final_e, 4)))

    return ReactionPrerollResult(
        intervals=out_intervals,
        triggered_count=triggered_count,
        rescued_sec=round(rescued_sec, 3),
        trigger_speech_starts=trigger_starts,
    )


def _mm_ss(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def _clean_token(word: str) -> str:
    return re.sub(r"[^\w]", "", word.lower(), flags=re.UNICODE)


def _in_drop_zone(ts: float, drop_zones: list[tuple[float, float, str, str]]) -> bool:
    return any(start <= ts <= end for start, end, _, _ in drop_zones)


def _compute_keep_zones(
    duration_sec: float,
    drop_zones: list[tuple[float, float, str, str]],
) -> list[tuple[float, float]]:
    if not drop_zones:
        return [(0.0, duration_sec)] if duration_sec > 0 else []

    ordered = sorted(
        (max(0.0, b), min(duration_sec, e)) for b, e, _, _ in drop_zones if e > b
    )
    merged: list[tuple[float, float]] = []
    for b, e in ordered:
        if not merged or b > merged[-1][1]:
            merged.append((b, e))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))

    keep: list[tuple[float, float]] = []
    cursor = 0.0
    for b, e in merged:
        if b > cursor:
            keep.append((cursor, b))
        cursor = max(cursor, e)
    if cursor < duration_sec:
        keep.append((cursor, duration_sec))
    return keep


_LATIN_SCRIPT_LANGS: frozenset[str] = frozenset(
    {
        "tr", "en", "de", "fr", "es", "it", "pt", "nl", "pl", "sv", "no", "da",
        "fi", "cs", "ro", "hu", "az", "id", "vi", "sk", "hr", "sl", "et", "lv",
        "lt", "ca", "gl", "eu", "ms", "tl", "af", "sq", "bs", "is", "mt", "cy",
    }
)
_CYRILLIC_SCRIPT_LANGS: frozenset[str] = frozenset({"ru", "uk", "bg", "sr", "be", "kk", "mk"})
_CJK_SCRIPT_LANGS: frozenset[str] = frozenset({"zh", "ja", "ko"})

_HALLUCINATION_CLUSTER_GAP_SEC: float = 2.5
_HALLUCINATION_ZERO_DUR_SEC: float = 0.015
_HALLUCINATION_LOW_AVG_PROB: float = 0.18
_HALLUCINATION_ANCHOR_MAX_PROB: float = 0.35
_HALLUCINATION_TAINTED_AVG_PROB: float = 0.25
_HALLUCINATION_TAINTED_RATIO: float = 0.40
_HALLUCINATION_STRETCHED_WORD_SEC: float = 2.5
_HALLUCINATION_STRETCHED_WORD_PROB: float = 0.30


def _is_latin_alpha(ch: str) -> bool:
    cp = ord(ch)
    return (0x0041 <= cp <= 0x007A) or (0x00C0 <= cp <= 0x024F) or (0x1E00 <= cp <= 0x1EFF)


def _is_cyrillic_alpha(ch: str) -> bool:
    cp = ord(ch)
    return 0x0400 <= cp <= 0x052F


def _is_cjk_alpha(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x3040 <= cp <= 0x30FF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x4E00 <= cp <= 0x9FFF)
        or (0xAC00 <= cp <= 0xD7AF)
    )


def _has_foreign_script(word: str, language: str) -> bool:
    """Return True if `word` contains alphabetic characters outside the expected script family.
    Latin gaming callouts (e.g. 'half hp', 'nice', 'stairs', 'push') are always permitted.
    When `language` is empty or 'auto', returns False to preserve multilingual transcripts.
    """
    lang = (language or "").strip().lower().split("-")[0].split("_")[0]
    if not lang or lang == "auto":
        return False
    in_latin = lang in _LATIN_SCRIPT_LANGS
    in_cyrillic = lang in _CYRILLIC_SCRIPT_LANGS
    in_cjk = lang in _CJK_SCRIPT_LANGS
    if not (in_latin or in_cyrillic or in_cjk):
        return False

    for ch in str(word or ""):
        if not ch.isalpha():
            continue
        if in_latin:
            if not _is_latin_alpha(ch):
                return True
        elif in_cyrillic:
            if not (_is_cyrillic_alpha(ch) or _is_latin_alpha(ch)):
                return True
        elif in_cjk:
            if not (_is_cjk_alpha(ch) or _is_latin_alpha(ch)):
                return True
    return False


def _filter_whisper_words(
    words: list[dict[str, Any]],
    drop_zones: list[tuple[float, float, str, str]],
    language: str = "auto",
) -> list[dict[str, Any]]:
    """Remove Whisper hallucinations (foreign-script gibberish, zero-duration repetition loops,
    ultra-low-confidence ghost clusters without anchor words, stretched single-word ghosts),
    collapse normal repetition loops, and filter isolated low-confidence 1-char noise.
    """
    candidates = [
        w for w in words if not _in_drop_zone(0.5 * (w["baslangic"] + w["bitis"]), drop_zones)
    ]
    if not candidates:
        return []

    # Group into local temporal clusters so ghost checks never chop individual words out of real sentences
    clusters: list[list[dict[str, Any]]] = []
    for w in candidates:
        w_start = float(w["baslangic"])
        if not clusters or (w_start - float(clusters[-1][-1]["bitis"])) > _HALLUCINATION_CLUSTER_GAP_SEC:
            clusters.append([w])
        else:
            clusters[-1].append(w)

    deduped: list[dict[str, Any]] = []
    for cl in clusters:
        n_cl = len(cl)
        foreign_flags = [_has_foreign_script(str(w.get("kelime", "")), language) for w in cl]
        foreign_cnt = sum(1 for f in foreign_flags if f)

        # Collapse >=4 consecutive repetitions; drop zero-duration collapsed loops completely (0 copies)
        zero_loop_indices: set[int] = set()
        normal_loop_drop_indices: set[int] = set()
        i = 0
        while i < n_cl:
            tok = _clean_token(str(cl[i].get("kelime", "")))
            if not tok:
                i += 1
                continue
            j = i + 1
            while (
                j < n_cl
                and _clean_token(str(cl[j].get("kelime", ""))) == tok
                and (float(cl[j]["baslangic"]) - float(cl[i]["baslangic"])) <= 6.0
            ):
                j += 1
            run_len = j - i
            if run_len >= 4:
                span = float(cl[j - 1]["bitis"]) - float(cl[i]["baslangic"])
                zero_cnt = sum(
                    1
                    for k in range(i, j)
                    if (float(cl[k]["bitis"]) - float(cl[k]["baslangic"])) <= _HALLUCINATION_ZERO_DUR_SEC
                )
                if span <= 0.15 or (zero_cnt / run_len) >= 0.75:
                    zero_loop_indices.update(range(i, j))
                else:
                    # Normal-duration human repetition (e.g. laughter "ha ha ha ha ha"): keep first 2 copies
                    normal_loop_drop_indices.update(range(i + 2, j))
            i = j

        surviving: list[dict[str, Any]] = []
        for idx, w in enumerate(cl):
            if foreign_flags[idx] or idx in zero_loop_indices or idx in normal_loop_drop_indices:
                continue
            if not _clean_token(str(w.get("kelime", ""))):
                continue
            surviving.append(w)

        if not surviving:
            continue

        tainted_cnt = foreign_cnt + len(zero_loop_indices)
        tainted = tainted_cnt > 0
        probs = [float(w.get("olasilik", 0.0)) for w in surviving]
        avg_prob = sum(probs) / len(probs)
        max_prob = max(probs)
        pos_dur_probs = [
            float(w.get("olasilik", 0.0))
            for w in surviving
            if (float(w["bitis"]) - float(w["baslangic"])) > _HALLUCINATION_ZERO_DUR_SEC
        ]

        # 1) Heavily contaminated cluster (>=40% foreign-script / zero-duration loop tokens)
        if tainted and (tainted_cnt / float(n_cl)) >= _HALLUCINATION_TAINTED_RATIO:
            continue
        # 2) Tainted cluster whose surviving tokens lack reliable positive-duration speech
        if tainted and (
            avg_prob < _HALLUCINATION_TAINTED_AVG_PROB
            or (pos_dur_probs and (sum(pos_dur_probs) / len(pos_dur_probs)) < _HALLUCINATION_LOW_AVG_PROB)
            or (len(surviving) <= 2 and max_prob < _HALLUCINATION_ANCHOR_MAX_PROB)
        ):
            continue
        # 3) Ultra-low-confidence ghost cluster with no real anchor word (preserves Kontrol 0.25-0.55)
        if avg_prob < _HALLUCINATION_LOW_AVG_PROB and max_prob < _HALLUCINATION_ANCHOR_MAX_PROB:
            continue
        # 4) Single stretched low-confidence ghost word (e.g. breath stretched across >=2.5s)
        if (
            len(surviving) == 1
            and (float(surviving[0]["bitis"]) - float(surviving[0]["baslangic"])) >= _HALLUCINATION_STRETCHED_WORD_SEC
            and probs[0] < _HALLUCINATION_STRETCHED_WORD_PROB
        ):
            continue

        deduped.extend(surviving)

    cleaned: list[dict[str, Any]] = []
    for k, w in enumerate(deduped):
        tok = _clean_token(w["kelime"])
        # Preserve CJK single-character words while filtering low-confidence Latin/Cyrillic 1-char noise
        is_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in tok)
        if not is_cjk and len(tok) <= 1 and float(w.get("olasilik", 0.0)) < 0.7:
            prev_close = k > 0 and (w["baslangic"] - deduped[k - 1]["bitis"]) <= 0.6
            next_close = k + 1 < len(deduped) and (deduped[k + 1]["baslangic"] - w["bitis"]) <= 0.6
            if not (prev_close and next_close):
                continue
        cleaned.append(w)

    return cleaned


def _text_preview(words: list[dict[str, Any]], limit: int = 90) -> str:
    if not words:
        return ""
    text = " ".join(w["kelime"].strip() for w in words if w["kelime"].strip())
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        return text[: limit - 3].rstrip() + "..."
    return text


def build_analysis_cache_path(
    video_path: Path,
    mic_track: int | None,
    game_track: int | None,
    language: str,
    model_name: str,
    initial_prompt: str = "",
    secondary_speech_track: int | None = None,
) -> Path:
    resolved = video_path.resolve()
    stat = resolved.stat()
    sec_part = f"|sec={secondary_speech_track}" if secondary_speech_track is not None else ""
    raw_key = (
        f"{resolved}|{stat.st_size}|{stat.st_mtime_ns}|"
        f"mic={mic_track}|game={game_track}{sec_part}|lang={language}|model={model_name}|"
        f"prompt={initial_prompt.strip()}"
    )
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:14]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"rough_analysis_{digest}.json"


def _cache_language_matches(requested_lang: str, cached_lang: str) -> bool:
    req = (requested_lang or "").strip().lower()
    if not req or req == "auto":
        return True
    return (cached_lang or "").strip().lower() == req


def analyze_video_for_rough_cut(
    video_path: Path,
    mic_track: int | None = None,
    game_track: int | None = None,
    language: str = "auto",
    model_name: str = "large-v3",
    device: str = "auto",
    initial_prompt: str = "",
    use_cache: bool = True,
    progress_callback: Callable[[float, str], None] | None = None,
    secondary_speech_track: int | None = None,
    isolate_whisper_subprocess: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Run or load cached multi-track audio & Whisper word-timestamp analysis for rough cut."""
    ctrl = get_active_controller()
    check_cancelled("rough_cut", ctrl)
    resolved_video = video_path.resolve()
    probe = probe_media(resolved_video)
    check_cancelled("rough_cut", ctrl)
    track_info = detect_audio_tracks(
        resolved_video,
        probe["ses_akislari"],
        mic_override=mic_track,
        game_override=game_track,
        secondary_speech_override=secondary_speech_track,
    )
    has_audio_streams = bool(probe.get("ses_akislari"))
    track_info["audio_present"] = has_audio_streams
    mic_no = int(track_info["mikrofon_kanal_no"]) if has_audio_streams else 0
    game_no = int(track_info["oyun_kanal_no"]) if has_audio_streams else 0
    mic_idx = int(track_info["mikrofon_indeks"])
    game_idx = int(track_info["oyun_indeks"])
    sec_idx = track_info.get("ikincil_konusma_indeks") if has_audio_streams else None
    sec_no = track_info.get("ikincil_konusma_kanal_no") if has_audio_streams else None

    cache_path = build_analysis_cache_path(
        resolved_video,
        mic_track=mic_no,
        game_track=game_no,
        language=language,
        model_name=model_name,
        initial_prompt=initial_prompt,
        secondary_speech_track=sec_no,
    )

    if use_cache and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            cached_lang = str((cached.get("transkript") or {}).get("dil") or "")
            if not has_audio_streams or _cache_language_matches(language, cached_lang):
                cached["video_yolu"] = str(resolved_video)
                if progress_callback is not None:
                    progress_callback(0.80, "cache_hit")
                return cache_path, cached
        except Exception:
            pass

    if not has_audio_streams:
        # Video-only B-Roll (drone, timelapse, silent camera): skip FFmpeg audio extraction & Whisper cleanly
        if progress_callback is not None:
            progress_callback(0.80, "analyzing_peaks")
        empty_silences = {"aktif_konusma_araliklari": [], "sessiz_araliklar": []}
        video_only_data: dict[str, Any] = {
            "video_adi": resolved_video.name,
            "video_yolu": str(resolved_video),
            "olusturulma_zamani": datetime.now(timezone.utc).isoformat(),
            "video_bilgisi": probe["video"],
            "ses_kanallari": track_info,
            "transkript": {
                "model": model_name,
                "cihaz": device,
                "dil": language,
                "dil_olasiligi": 0.0,
                "segmentler": [],
                "kelimeler": [],
            },
            "sessizlikler": empty_silences,
            "mic_sessizlikler": empty_silences,
            "ikincil_sessizlikler": None,
            "oyun_enerji": {"yuzdelikler": {}, "saniye_bazli": []},
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(video_only_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return cache_path, video_only_data

    if progress_callback is not None:
        progress_callback(0.08, "extracting_audio")

    ffmpeg_bin, _ = ensure_ffmpeg_in_path()
    work_dir = Path(tempfile.mkdtemp(prefix="kliptakt_rc_"))
    if ctrl is not None:
        ctrl.register_temp_dir(str(work_dir))
    try:
        mic_wav = work_dir / "mic_16k.wav"
        game_wav = work_dir / "game_16k.wav"
        sec_wav = work_dir / "sec_speech_16k.wav"
        speech_mix_wav = work_dir / "speech_mix_16k.wav"
        err_log = work_dir / "ffmpeg_err.log"

        cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-i",
            str(resolved_video),
            "-map",
            f"0:a:{mic_idx}",
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(mic_wav),
        ]
        if mic_idx != game_idx:
            cmd.extend(
                [
                    "-map",
                    f"0:a:{game_idx}",
                    "-vn",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(game_wav),
                ]
            )
        if sec_idx is not None:
            cmd.extend(
                [
                    "-map",
                    f"0:a:{sec_idx}",
                    "-vn",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(sec_wav),
                ]
            )

        check_cancelled("rough_cut_extract", ctrl)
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
                ret = wait_proc_cancellable(proc, stage="rough_cut_extract", controller=ctrl)
            except OperationCancelled:
                raise
            finally:
                if ctrl is not None:
                    ctrl.unregister_proc(proc)
        if ret != 0:
            err_tail = err_log.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise RuntimeError(f"FFmpeg rough cut extraction failed (exit {ret}):\n{err_tail}")
        if mic_idx == game_idx:
            shutil.copyfile(mic_wav, game_wav)

        check_cancelled("rough_cut", ctrl)
        if progress_callback is not None:
            progress_callback(0.20, "analyzing_peaks")

        mic_array, mic_sr = load_wav_as_numpy(mic_wav)
        game_array, game_sr = load_wav_as_numpy(game_wav)

        mic_silences = analyze_mic_silences(mic_array, mic_sr, min_silence_sec=0.30)
        sec_silences: dict[str, Any] | None = None
        check_cancelled("rough_cut", ctrl)
        if sec_idx is not None:
            sec_array, sec_sr = load_wav_as_numpy(sec_wav)
            sec_silences = analyze_mic_silences(sec_array, sec_sr, min_silence_sec=0.30)
            check_cancelled("rough_cut", ctrl)
            audio_dur = max(
                len(mic_array) / float(max(1, mic_sr)),
                len(sec_array) / float(max(1, sec_sr)),
                float(probe["video"].get("sure_sn") or 0.0),
            )
            silences = merge_speech_activity_union(
                mic_silences,
                sec_silences,
                duration_sec=audio_dur,
                min_silence_sec=0.30,
            )
        else:
            silences = mic_silences

        game_energy = analyze_action_peaks(game_array, game_sr)
        check_cancelled("rough_cut", ctrl)

        tr_cache = build_transcript_cache_path(
            video_path=resolved_video,
            audio_stream_index=mic_idx,
            language=language,
            model_name=model_name,
            initial_prompt=initial_prompt,
            secondary_audio_stream_index=sec_idx,
        )
        tr_res: TranscriptResult | None = None
        if use_cache and tr_cache.is_file():
            try:
                cached_tr = TranscriptResult.load_json(tr_cache)
                if (
                    (cached_tr.segments or cached_tr.checked_with_retry)
                    and _cache_language_matches(language, cached_tr.language)
                ):
                    tr_res = cached_tr
                    if progress_callback is not None:
                        progress_callback(0.80, "cache_hit")
            except Exception:
                tr_res = None

        if tr_res is None:
            whisper_audio = mic_array
            if sec_idx is not None:
                # Mix ONLY the two speech tracks (mic + Discord) into a temporary 16kHz mono WAV
                mix_cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(mic_wav),
                    "-i",
                    str(sec_wav),
                    "-filter_complex",
                    "[0:a][1:a]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[aout]",
                    "-map",
                    "[aout]",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    str(speech_mix_wav),
                ]
                check_cancelled("rough_cut_extract", ctrl)
                with open(err_log, "wb") as ef:
                    mix_proc = subprocess.Popen(
                        mix_cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=ef,
                        creationflags=SUBPROCESS_FLAGS,
                    )
                    if ctrl is not None:
                        ctrl.register_proc(mix_proc)
                    try:
                        mix_ret = wait_proc_cancellable(
                            mix_proc, stage="rough_cut_extract", controller=ctrl
                        )
                    except OperationCancelled:
                        raise
                    finally:
                        if ctrl is not None:
                            ctrl.unregister_proc(mix_proc)
                if mix_ret != 0:
                    err_tail = err_log.read_text(encoding="utf-8", errors="replace")[-1200:]
                    raise RuntimeError(
                        f"FFmpeg speech mix failed (exit {mix_ret}):\n{err_tail}"
                    )
                if not isolate_whisper_subprocess:
                    whisper_audio, _ = load_wav_as_numpy(speech_mix_wav)

            if progress_callback is not None:
                progress_callback(0.26, "transcribing")

            def _on_whisper_progress(ratio: float) -> None:
                if progress_callback is not None:
                    progress_callback(0.26 + 0.54 * ratio, "transcribing")

            if isolate_whisper_subprocess:
                target_wav = speech_mix_wav if sec_idx is not None else mic_wav
                tr_res = transcribe_in_subprocess(
                    wav_path=target_wav,
                    output_json_path=tr_cache,
                    video_name=resolved_video.name,
                    model_name=model_name,
                    device=device,
                    language=language,
                    initial_prompt=initial_prompt,
                    progress_callback=_on_whisper_progress,
                )
            else:
                transcriber = WhisperTranscriber(model_name=model_name, device=device)
                tr_res = transcriber.transcribe_numpy(
                    audio_array=whisper_audio,
                    video_name=resolved_video.name,
                    language=language,
                    initial_prompt=initial_prompt,
                    progress_callback=_on_whisper_progress,
                )
                tr_res.save_json(tr_cache)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        if ctrl is not None and not work_dir.exists():
            ctrl.unregister_temp_dir(str(work_dir))

    check_cancelled("rough_cut", ctrl)

    analysis_data: dict[str, Any] = {
        "video_adi": resolved_video.name,
        "video_yolu": str(resolved_video),
        "olusturulma_zamani": datetime.now(timezone.utc).isoformat(),
        "video_bilgisi": probe["video"],
        "ses_kanallari": track_info,
        "transkript": {
            "model": tr_res.model,
            "cihaz": tr_res.device,
            "dil": tr_res.language,
            "dil_olasiligi": tr_res.language_probability,
            "segmentler": tr_res.segments_legacy(),
            "kelimeler": tr_res.all_words_legacy(),
        },
        "sessizlikler": silences,
        "mic_sessizlikler": mic_silences,
        "ikincil_sessizlikler": sec_silences,
        "oyun_enerji": game_energy,
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(analysis_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return cache_path, analysis_data


def build_rough_cut_plan(
    analysis_data: dict[str, Any],
    output_plan_path: Path,
    profile_key: str = "relaxed",
    custom_params: dict[str, float] | None = None,
    drop_zones: list[tuple[float, float, str, str]] | None = None,
) -> dict[str, Any]:
    """Generate rough cut clip list and markers from cached analysis JSON in <1 second."""
    check_cancelled("rough_cut")
    base_prof = CUT_PROFILES.get(profile_key, CUT_PROFILES["relaxed"])
    overrides = custom_params or {}

    pad_start = float(overrides.get("pad_start", base_prof.pad_start))
    pad_end = float(overrides.get("pad_end", base_prof.pad_end))
    max_silence = float(overrides.get("max_silence", base_prof.max_silence))
    merge_gap = float(overrides.get("merge_gap", base_prof.merge_gap))
    action_pre = float(overrides.get("action_pre", base_prof.action_pre))
    action_post = float(overrides.get("action_post", base_prof.action_post))
    focus_back = float(overrides.get("focus_back", base_prof.focus_back))
    control_max_duration = float(
        overrides.get("control_max_duration", base_prof.control_max_duration)
    )
    reaction_silence_threshold_sec, reaction_preroll_sec = resolve_profile_reaction_params(
        profile_key=profile_key if profile_key in CUT_PROFILES else "relaxed",
        custom_params=overrides,
    )

    active_drops = drop_zones or []
    duration_sec = float(analysis_data["video_bilgisi"]["sure_sn"])
    game_energy = analysis_data["oyun_enerji"]
    game_seconds = game_energy["saniye_bazli"]
    peak_sec_set = {int(x["saniye"]) for x in game_seconds if x.get("aksiyon_piki")}

    percentiles = game_energy.get("yuzdelikler") or {}
    p90_peak = float((percentiles.get("peak_100ms_dbfs") or {}).get("p90", -34.68))
    p90_rms = float((percentiles.get("rms_dbfs") or {}).get("p90", -38.94))
    mid_high_peak_set = {
        int(x["saniye"])
        for x in game_seconds
        if float(x.get("peak_100ms_dbfs", -90.0)) >= p90_peak
        or float(x.get("rms_dbfs", -90.0)) >= p90_rms
    }

    keep_zones = _compute_keep_zones(duration_sec, active_drops)
    transcript_lang = str((analysis_data.get("transkript") or {}).get("dil") or "auto")
    clean_words = _filter_whisper_words(
        analysis_data["transkript"]["kelimeler"],
        active_drops,
        language=transcript_lang,
    )
    has_transcript_words = bool(clean_words)

    clips: list[dict[str, Any]] = []
    focus_moments: list[float] = []
    reaction_moments: list[float] = []
    total_reaction_triggers = 0
    total_reaction_rescued_sec = 0.0

    def _has_nearby_game_peak(ts: float, radius: float = 4.0) -> bool:
        lo = int(ts - radius)
        hi = int(ts + radius) + 1
        return any(
            s in mid_high_peak_set and (ts - radius) <= s <= (ts + radius)
            for s in range(lo, hi)
        )

    def _append_speech_group(
        group: list[dict[str, Any]],
        z_start: float,
        z_end: float,
        target: list[RoughCutCandidateSegment],
    ) -> None:
        g_start = float(group[0]["baslangic"])
        g_end = float(group[-1]["bitis"])
        if (
            len(group) == 1
            and (g_end - g_start) < 0.25
            and float(group[0].get("olasilik", 0.0)) < 0.45
        ):
            return
        if focus_back > 0.0 and _has_nearby_game_peak(g_start, 4.0):
            sel_start = max(z_start, g_start - focus_back)
            focus_moments.append(round(g_start, 3))
        else:
            sel_start = max(z_start, g_start - pad_start)
        sel_end = min(z_end, g_end + pad_end)
        if sel_end > sel_start:
            target.append(
                RoughCutCandidateSegment(
                    start_sec=sel_start,
                    end_sec=sel_end,
                    kind="speech",
                    raw_start_sec=g_start,
                    raw_end_sec=g_end,
                )
            )

    for z_start, z_end in keep_zones:
        check_cancelled("rough_cut")
        z_words = [
            w for w in clean_words if z_start <= 0.5 * (w["baslangic"] + w["bitis"]) <= z_end
        ]
        candidate_segments: list[RoughCutCandidateSegment] = []

        if z_words:
            group: list[dict[str, Any]] = [z_words[0]]
            for w in z_words[1:]:
                if (w["baslangic"] - group[-1]["bitis"]) <= max_silence:
                    group.append(w)
                else:
                    _append_speech_group(group, z_start, z_end, candidate_segments)
                    group = [w]
            if group:
                _append_speech_group(group, z_start, z_end, candidate_segments)

        # Dual-speech OR/union intervals (fallback ONLY when Whisper transcript has no words;
        # when words exist, they already come from the mic+Discord mix and raw RMS dip-noise
        # must never glue onto real speech/action clips)
        union_speech = (analysis_data.get("sessizlikler") or {}).get("aktif_konusma_araliklari") or []
        if union_speech and not has_transcript_words:
            z_active: list[tuple[float, float]] = []
            for item in union_speech:
                ab = max(z_start, float(item["baslangic"]))
                ae = min(z_end, float(item["bitis"]))
                if ae > ab:
                    z_active.append((ab, ae))
            if z_active:
                z_active.sort(key=lambda pair: pair[0])
                grp_b, grp_e = z_active[0]
                for ab, ae in z_active[1:]:
                    if (ab - grp_e) <= max_silence:
                        grp_e = max(grp_e, ae)
                    else:
                        candidate_segments.append(
                            RoughCutCandidateSegment(
                                start_sec=max(z_start, grp_b - pad_start),
                                end_sec=min(z_end, grp_e + pad_end),
                                kind="speech",
                                raw_start_sec=grp_b,
                                raw_end_sec=grp_e,
                            )
                        )
                        grp_b, grp_e = ab, ae
                candidate_segments.append(
                    RoughCutCandidateSegment(
                        start_sec=max(z_start, grp_b - pad_start),
                        end_sec=min(z_end, grp_e + pad_end),
                        kind="speech",
                        raw_start_sec=grp_b,
                        raw_end_sec=grp_e,
                    )
                )

        for sec in sorted(peak_sec_set):
            if z_start <= sec < z_end:
                act_s = max(z_start, float(sec) - action_pre)
                act_e = min(z_end, float(sec) + action_post)
                if act_e > act_s:
                    candidate_segments.append(
                        RoughCutCandidateSegment(
                            start_sec=act_s,
                            end_sec=act_e,
                            kind="action",
                            raw_start_sec=act_s,
                            raw_end_sec=act_e,
                        )
                    )

        if not candidate_segments:
            continue

        preroll_res = apply_reaction_preroll(
            candidate_segments,
            reaction_silence_threshold_sec=reaction_silence_threshold_sec,
            reaction_preroll_sec=reaction_preroll_sec,
            min_bound_sec=z_start,
            max_bound_sec=z_end,
        )
        total_reaction_triggers += preroll_res.triggered_count
        total_reaction_rescued_sec += preroll_res.rescued_sec
        reaction_moments.extend(preroll_res.trigger_speech_starts)
        intervals = list(preroll_res.intervals)
        if not intervals:
            continue

        intervals.sort(key=lambda x: x[0])
        merged: list[tuple[float, float]] = [intervals[0]]
        for b, e in intervals[1:]:
            pb, pe = merged[-1]
            if (b - pe) < merge_gap:
                merged[-1] = (pb, max(pe, e))
            else:
                merged.append((b, e))

        for b, e in merged:
            c_words = [w for w in z_words if b <= 0.5 * (w["baslangic"] + w["bitis"]) <= e]
            c_peaks = [s for s in range(int(b), int(e) + 1) if s in peak_sec_set and b <= s <= e]
            c_focus = [t for t in focus_moments if b <= t <= e]
            c_reaction = [t for t in reaction_moments if b <= t <= e]
            dur = e - b
            # Drop 0-word mic RMS noise (breaths, cup noise, keyboard clicks) when transcript exists
            if has_transcript_words and len(c_words) == 0 and len(c_peaks) == 0:
                continue
            if dur < 0.6 and len(c_peaks) == 0 and len(c_words) < 2:
                continue

            avg_prob = (
                round(statistics.mean(float(w.get("olasilik", 0.0)) for w in c_words), 3)
                if c_words
                else 0.0
            )
            preview = _text_preview(c_words, limit=90)
            focus_note = f" [-{focus_back:.0f}s]" if c_focus else ""
            reaction_note = f" [Reaction -{reaction_preroll_sec:.1f}s]" if c_reaction else ""

            if len(c_peaks) >= 1:
                label = "Aksiyon"
                if preview:
                    reason = f"Action peak ({len(c_peaks)}s){focus_note}{reaction_note} + speech: \"{preview}\""
                else:
                    reason = f"Audio action peak ({len(c_peaks)}s, -{action_pre:.1f}s / +{action_post:.1f}s)"
            elif c_focus:
                label = "Aksiyon"
                reason = f"Focus pre-roll (-{focus_back:.1f}s) + speech: \"{preview}\""
            elif (c_words and avg_prob < 0.55) or dur > control_max_duration:
                label = "Kontrol"
                if c_words and avg_prob < 0.55:
                    reason = f"Low confidence ({avg_prob:.2f}) - review: \"{preview}\""
                else:
                    reason = f"Long continuous segment ({dur:.1f}s > {control_max_duration:.0f}s): \"{preview}\""
            else:
                label = "Anlatim"
                if c_reaction and preview:
                    reason = f"Reaction pre-roll (-{reaction_preroll_sec:.1f}s) + dialogue: \"{preview}\""
                elif preview:
                    reason = f"Dialogue: \"{preview}\""
                else:
                    reason = "Speech activity (Mic / Discord)"

            clips.append(
                {
                    "klip_no": len(clips) + 1,
                    "start_sec": round(b, 3),
                    "end_sec": round(e, 3),
                    "sure_sn": round(dur, 3),
                    "baslangic_mm_ss": _mm_ss(b),
                    "bitis_mm_ss": _mm_ss(e),
                    "etiket": label,
                    "sebep": reason,
                    "kelime_sayisi": len(c_words),
                    "ort_olasilik": avg_prob,
                    "aksiyon_pik_sayisi": len(c_peaks),
                    "odaklanma_korumasi": len(c_focus),
                    "tepki_on_payi": len(c_reaction),
                }
            )

    # Fallback: if video is completely silent and has zero peaks, keep full range so export never produces 0 clips
    if not clips and duration_sec > 0:
        clips.append(
            {
                "klip_no": 1,
                "start_sec": 0.0,
                "end_sec": round(duration_sec, 3),
                "sure_sn": round(duration_sec, 3),
                "baslangic_mm_ss": _mm_ss(0.0),
                "bitis_mm_ss": _mm_ss(duration_sec),
                "etiket": "Kontrol",
                "sebep": "No speech or action peaks detected; full clip retained for review.",
                "kelime_sayisi": 0,
                "ort_olasilik": 0.0,
                "aksiyon_pik_sayisi": 0,
                "odaklanma_korumasi": 0,
            }
        )

    rough_duration = round(sum(c["sure_sn"] for c in clips), 3)
    removed_total = round(max(0.0, duration_sec - rough_duration), 3)

    label_distribution: dict[str, dict[str, Any]] = {}
    for lb in ("Aksiyon", "Anlatim", "Kontrol"):
        sub = [c for c in clips if c["etiket"] == lb]
        label_distribution[lb] = {
            "klip_sayisi": len(sub),
            "toplam_sn": round(sum(c["sure_sn"] for c in sub), 2),
            "toplam_dk": round(sum(c["sure_sn"] for c in sub) / 60.0, 2),
        }

    plan: dict[str, Any] = {
        "video_adi": analysis_data["video_adi"],
        "video_yolu": analysis_data["video_yolu"],
        "olusturulma_zamani": datetime.now(timezone.utc).isoformat(),
        "profil": profile_key,
        "video_bilgisi": analysis_data["video_bilgisi"],
        "ses_kanallari": {
            "mikrofon_kanal_no": analysis_data["ses_kanallari"]["mikrofon_kanal_no"],
            "oyun_kanal_no": analysis_data["ses_kanallari"]["oyun_kanal_no"],
            "ikincil_konusma_kanal_no": analysis_data["ses_kanallari"].get("ikincil_konusma_kanal_no"),
            "miks_kanal_no": analysis_data["ses_kanallari"]["miks_kanal_no"],
            "toplam_ses_akisi": len(analysis_data["ses_kanallari"]["kanallar"]),
        },
        "kurallar": {
            "nefes_payi_bas_sn": pad_start,
            "nefes_payi_son_sn": pad_end,
            "maks_sessizlik_sn": max_silence,
            "aksiyon_on_pay_sn": action_pre,
            "aksiyon_son_pay_sn": action_post,
            "birlestirme_boslugu_sn": merge_gap,
            "odaklanma_geri_cekme_sn": focus_back,
            "tepki_sessizlik_esigi_sn": reaction_silence_threshold_sec,
            "tepki_on_payi_sn": reaction_preroll_sec,
            "kontrol_max_sure_sn": control_max_duration,
        },
        "ozet": {
            "ham_sure_sn": round(duration_sec, 3),
            "ham_sure_dk": round(duration_sec / 60.0, 2),
            "kaba_kurgu_sure_sn": rough_duration,
            "kaba_kurgu_sure_dk": round(rough_duration / 60.0, 2),
            "atilan_toplam_sn": removed_total,
            "atilan_toplam_dk": round(removed_total / 60.0, 2),
            "kazanc_yuzde": round((removed_total / duration_sec) * 100.0, 1) if duration_sec > 0 else 0.0,
            "klip_sayisi": len(clips),
            "tepki_on_payi_tetikleme": total_reaction_triggers,
            "tepki_on_payi_kurtarilan_sn": round(total_reaction_rescued_sec, 2),
            "etiket_dagilimi": label_distribution,
        },
        "klipler": clips,
    }

    diag_msg = (
        f"rough_cut_reaction_preroll video={analysis_data.get('video_adi', '')} "
        f"profile={profile_key} triggered={total_reaction_triggers} "
        f"rescued_sec={total_reaction_rescued_sec:.2f} "
        f"threshold_sec={reaction_silence_threshold_sec:.1f} "
        f"preroll_sec={reaction_preroll_sec:.2f}"
    )
    logger.info(diag_msg)
    append_diag_log(diag_msg)

    output_plan_path.parent.mkdir(parents=True, exist_ok=True)
    output_plan_path.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return plan
