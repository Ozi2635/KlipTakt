"""Headless AI Edit (Phase 1) planner for multi-track raw and pre-cut videos.
Reuses cached Whisper word timestamps and game audio energy from rough_cut,
chunks into 4-12s fine-grained blocks, runs windowed Ollama/Gemini drop selection
with strict game-action locking, overlap resolution, anomaly guardrails, and
profile drop caps, and exports cut or disabled-clip NLE timeline plans.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from core import CACHE_DIR
from core.audio_analyzer import ACTIVE_SIGNAL_FLOOR_DB, silences_to_speech_intervals
from core.cancellation import OperationCancelled, check_cancelled
from core.gemini_models import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_FALLBACK_MODELS as _GEMINI_FALLBACK_MODELS,
    GEMINI_MODEL_CHOICES,
    GeminiAPIError,
    build_gemini_candidate_models,
    is_gemini_auth_error,
    is_gemini_model_unavailable_error,
    is_gemini_quota_error,
)
from core.logging_utils import append_diag_log
from core.rough_cut import (
    RoughCutCandidateSegment,
    _filter_whisper_words,
    _mm_ss,
    _text_preview,
    apply_reaction_preroll,
    resolve_profile_reaction_params,
)
from core.shorts_ai import (
    DEFAULT_OLLAMA_MODEL,
    build_ollama_options,
    strip_think_blocks,
    unload_ollama_model,
)

AI_AGGRESSIVENESS_TO_CUT_PROFILE: dict[str, str] = {
    "strict": "tight",
    "balanced": "balanced",
    "light": "relaxed",
}

AGGRESSIVENESS_MAX_DROP: dict[str, float] = {
    "light": 0.30,
    "balanced": 0.50,
    "strict": 0.70,
}

AGGRESSIVENESS_MERGE_GAP: dict[str, float] = {
    "light": 4.5,
    "balanced": 3.5,
    "strict": 2.0,
}

WINDOW_ANOMALY_TRIGGER_RATIO: float = 0.85
WINDOW_SOFT_CAP_RATIO: float = 0.78
AI_SELECTION_CACHE_SCHEMA_VERSION: int = 1

VALID_DROP_REASONS: tuple[str, ...] = (
    "retake",
    "filler",
    "dead_air",
    "off_topic",
    "user_note",
)

_REASON_RESTORE_ORDER: dict[str, int] = {
    "off_topic": 0,
    "dead_air": 1,
    "filler": 2,
    "user_note": 3,
    "retake": 4,
}

_SENT_END_PUNCT = (".", "?", "!", "。", "？", "！")

OLLAMA_AI_EDIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "drops": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "reason": {"type": "string", "enum": list(VALID_DROP_REASONS)},
                },
                "required": ["id", "reason"],
            },
        }
    },
    "required": ["drops"],
}

_UNIVERSAL_DECISION_RULES = (
    "Universal editing rules (apply to every game and creator):\n"
    "1. Setup->Payoff Context: If you keep a setup (target callout, question, plan, or build-up), NEVER drop "
    "its following payoff (hit, reaction, answer, or outcome block); conversely, if you keep a payoff/reaction, "
    "preserve the brief 1-sentence leading setup context needed to understand it.\n"
    "2. Short Reaction > Long Side Monologue: Do NOT mistake long, grammatically smooth off-topic side monologues "
    "for high-value narration (drop as 'off_topic'). Prioritize short, high-energy in-the-moment reactions, "
    "jokes, and punchlines (including blocks tagged 'reaction_preroll') over long tangential side talk.\n"
    "3. Meta-Chatter & Repetition Filtering: Drop unscripted session/recording meta-talk (e.g. 'bir maç/posta daha atayım', "
    "'bir şeyler çıkarsa kapanışa geçeriz', 'yoruldum', matchmaking queue or menu waiting commentary) and repeated "
    "second tellings of the same complaint or side tangent — in STRICT mode, drop them even when spoken fluently. "
    "Preserve the video's meaningful opening greeting/topic hook and genuine closing sign-off unless the user edit note asks to remove them.\n"
    "4. User Edit Note Absolute Priority: When a User edit note is provided, it overrides ALL general pacing, "
    "aggressiveness, and filtering rules above."
)

_SYSTEM_PROMPT = (
    "You are a precision video editor performing a transcript-based AI cut pass. "
    "ROLE BOUNDARY (CRITICAL): You are a video editor, NOT a content moderator. The creator's in-game "
    "excitement, casual slang, mild profanity, or playful banter are entertaining action moments, NOT policy "
    "violations — NEVER drop or censor them for being 'disrespectful' or 'aggressive'. "
    "Given numbered timestamped macro transcript blocks (up to ~20-30s each), return ONLY the IDs of blocks "
    "that should be REMOVED (dropped). Never drop blocks marked 'LOCKED: GAME ACTION'. "
    "Allowed drop reasons: retake, filler, dead_air, off_topic, user_note. "
    "Strict 'retake' rule: sentences continuing or clarifying a thought with connectors such as "
    "'yani', 'mesela', 'işte', 'I mean', 'for example' are NOT retakes. Only mark 'retake' when the "
    "speaker visibly stumbles and restarts the exact same sentence. "
    "Humming/filler rule: non-verbal melody/humming or isolated sigh blocks (e.g. 'ta ra ra', "
    "'dı rı rı', 'da ra ra', standalone sighs/humming) should be dropped with reason 'filler'. "
    f"{_UNIVERSAL_DECISION_RULES}\n"
    'Respond strictly with valid JSON: {"drops": [{"id": 14, "reason": "retake"}]}.'
)

_AGGRESSIVENESS_GUIDES: dict[str, str] = {
    "light": (
        "Profile: LIGHT (conservative). Only drop obvious retakes/stumbles, pure dead air, "
        "or unmistakable filler. Preserve jokes, tangents, and borderline commentary. Max ~30% removed."
    ),
    "balanced": (
        "Profile: BALANCED. Drop retakes, repeated phrases, filler/hesitation blocks, "
        "dead air, and clearly off-topic rambling. Preserve story flow, setup->payoff pairs, reactions, and high-action moments. Max ~50% removed."
    ),
    "strict": (
        "Profile: STRICT (tight YouTube pacing). Aggressively remove retakes, filler, dead air, "
        "in-recording meta-chatter ('bir maç/posta daha atayım', 'yoruldum', queue/menu waiting talk), "
        "second/repeated complaints, and long off-topic side monologues — even if spoken fluently — while preserving "
        "the opening greeting/hook, setup->payoff context, short high-energy reactions, and closing sign-off. Max ~70% removed."
    ),
}


@dataclass
class AIEditBlock:
    block_id: int
    start_sec: float
    end_sec: float
    text: str
    word_count: int
    locked_action: bool = False
    action_level: str = "low"  # "low" | "mid" | "high"
    has_speech: bool = True
    speaker_source: str = ""  # "" | "mic" | "discord" | "both"
    raw_start_sec: float | None = None

    @property
    def duration_sec(self) -> float:
        return round(max(0.0, self.end_sec - self.start_sec), 3)

    @property
    def speech_start_sec(self) -> float:
        return float(self.raw_start_sec) if self.raw_start_sec is not None else float(self.start_sec)

    @property
    def preroll_sec(self) -> float:
        if not self.has_speech or self.raw_start_sec is None:
            return 0.0
        return round(max(0.0, float(self.raw_start_sec) - float(self.start_sec)), 3)


@dataclass
class AIEditSelection:
    blocks: list[AIEditBlock]
    dropped_ids: dict[int, str] = field(default_factory=dict)
    windows_total: int = 0
    windows_processed: int = 0
    windows_kept_failsafe: int = 0
    anomaly_windows_rejected: int = 0
    window_soft_capped_count: int = 0
    capped_restored_count: int = 0
    engine: str = "ollama"
    last_error: str = ""


def _log_ai_edit(message: str) -> None:
    append_diag_log(f"ai_edit {message}")


def build_ai_selection_cache_path(
    video_path: Path,
    whisper_lang: str,
    whisper_model: str,
    ai_engine: str,
    ai_model: str,
    aggressiveness: str,
    edit_note: str = "",
    initial_prompt: str = "",
    mic_track: int | None = None,
    game_track: int | None = None,
    secondary_speech_track: int | None = None,
    cache_dir: Path | None = None,
) -> Path:
    """Build deterministic .cache/ai_selection_<hash>.json key for reusing LLM block selections
    across Cut <-> Disable and DaVinci <-> Premiere re-exports without re-running the LLM.
    """
    target_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved = video_path.resolve()
    try:
        stat = resolved.stat()
        video_fp = f"{resolved}|{stat.st_size}|{stat.st_mtime_ns}"
    except OSError:
        video_fp = str(resolved)

    norm_lang = str(whisper_lang or "auto").strip().lower() or "auto"
    norm_wmodel = str(whisper_model or "large-v3").strip().lower()
    norm_engine = str(ai_engine or "ollama").strip().lower()
    norm_amodel = str(ai_model or "").strip().lower()
    norm_agg = str(aggressiveness or "balanced").strip().lower()
    note_hash = hashlib.sha256(str(edit_note or "").strip().encode("utf-8")).hexdigest()
    prompt_hash = hashlib.sha256(str(initial_prompt or "").strip().encode("utf-8")).hexdigest()[:16]
    raw_key = (
        f"{video_fp}|lang={norm_lang}|wmodel={norm_wmodel}|"
        f"mic={mic_track}|game={game_track}|sec={secondary_speech_track}|"
        f"prompt={prompt_hash}|engine={norm_engine}|amodel={norm_amodel}|"
        f"agg={norm_agg}|note={note_hash}|sv={AI_SELECTION_CACHE_SCHEMA_VERSION}"
    )
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:14]
    return target_dir / f"ai_selection_{digest}.json"


def save_ai_selection_cache(
    selection: AIEditSelection,
    cache_path: Path,
) -> bool:
    """Persist a healthy AIEditSelection to JSON cache. Never caches partial/failsafe runs."""
    if selection.windows_kept_failsafe > 0:
        return False
    if selection.windows_total > 0 and selection.windows_processed == 0:
        return False

    payload: dict[str, Any] = {
        "schema_version": AI_SELECTION_CACHE_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "engine": selection.engine,
        "windows_total": int(selection.windows_total),
        "windows_processed": int(selection.windows_processed),
        "windows_kept_failsafe": int(selection.windows_kept_failsafe),
        "anomaly_windows_rejected": int(selection.anomaly_windows_rejected),
        "window_soft_capped_count": int(selection.window_soft_capped_count),
        "capped_restored_count": int(selection.capped_restored_count),
        "last_error": str(selection.last_error or ""),
        "dropped_ids": {str(int(k)): str(v) for k, v in selection.dropped_ids.items()},
        "blocks": [
            {
                "block_id": int(b.block_id),
                "start_sec": float(b.start_sec),
                "end_sec": float(b.end_sec),
                "text": str(b.text),
                "word_count": int(b.word_count),
                "locked_action": bool(b.locked_action),
                "action_level": str(b.action_level),
                "has_speech": bool(b.has_speech),
                "speaker_source": str(b.speaker_source),
                "raw_start_sec": float(b.raw_start_sec) if b.raw_start_sec is not None else None,
            }
            for b in selection.blocks
        ],
    }
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return True
    except OSError:
        return False


def load_ai_selection_cache(cache_path: Path) -> AIEditSelection | None:
    """Load a previously cached healthy AIEditSelection; returns None on miss or corruption."""
    if not cache_path.is_file():
        return None
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        if int(raw.get("schema_version", 0)) != AI_SELECTION_CACHE_SCHEMA_VERSION:
            return None
        windows_total = int(raw.get("windows_total", 0))
        windows_processed = int(raw.get("windows_processed", 0))
        windows_kept_failsafe = int(raw.get("windows_kept_failsafe", 0))
        if windows_kept_failsafe > 0 or (windows_total > 0 and windows_processed == 0):
            return None

        raw_blocks = raw.get("blocks")
        raw_drops = raw.get("dropped_ids")
        if not isinstance(raw_blocks, list) or not isinstance(raw_drops, dict):
            return None

        blocks: list[AIEditBlock] = []
        for item in raw_blocks:
            if not isinstance(item, dict):
                return None
            raw_s = item.get("raw_start_sec")
            blocks.append(
                AIEditBlock(
                    block_id=int(item["block_id"]),
                    start_sec=float(item["start_sec"]),
                    end_sec=float(item["end_sec"]),
                    text=str(item.get("text", "")),
                    word_count=int(item.get("word_count", 0)),
                    locked_action=bool(item.get("locked_action", False)),
                    action_level=str(item.get("action_level", "low")),
                    has_speech=bool(item.get("has_speech", True)),
                    speaker_source=str(item.get("speaker_source", "")),
                    raw_start_sec=float(raw_s) if raw_s is not None else None,
                )
            )
        dropped_ids = {int(k): str(v) for k, v in raw_drops.items()}
        return AIEditSelection(
            blocks=blocks,
            dropped_ids=dropped_ids,
            windows_total=windows_total,
            windows_processed=windows_processed,
            windows_kept_failsafe=windows_kept_failsafe,
            anomaly_windows_rejected=int(raw.get("anomaly_windows_rejected", 0)),
            window_soft_capped_count=int(raw.get("window_soft_capped_count", 0)),
            capped_restored_count=int(raw.get("capped_restored_count", 0)),
            engine=str(raw.get("engine", "ollama")),
            last_error=str(raw.get("last_error", "")),
        )
    except Exception:
        return None


def _sleep_cancellable(seconds: float, stage: str) -> None:
    """Sleep in short slices so cancellation stops waiting promptly."""
    remaining = max(0.0, float(seconds))
    while remaining > 0.0:
        check_cancelled(stage)
        chunk = min(0.5, remaining)
        time.sleep(chunk)
        remaining -= chunk


def _is_sentence_end_token(word: str) -> bool:
    cleaned = word.strip().rstrip("\"'”’)]}")
    if not cleaned:
        return False
    if cleaned.endswith("...") or cleaned.endswith("…"):
        return False
    return cleaned.endswith(_SENT_END_PUNCT)


def _format_block_line(block: AIEditBlock) -> str:
    ts = f"{_mm_ss(block.start_sec)}-{_mm_ss(block.end_sec)}"
    if block.locked_action:
        return f"[#{block.block_id} | {ts} | {block.duration_sec:.1f}s | LOCKED: GAME ACTION]"
    act_tag = f" | action:{block.action_level}" if block.action_level in ("mid", "high") else ""
    spk_tag = f" | {block.speaker_source}" if block.speaker_source in ("mic", "discord", "both") else ""
    pre_tag = f" | reaction_preroll:{block.preroll_sec:.1f}s" if block.preroll_sec >= 0.5 else ""
    safe_text = re.sub(r"\s+", " ", block.text).strip()
    return f'[#{block.block_id} | {ts} | {block.duration_sec:.1f}s{act_tag}{spk_tag}{pre_tag}] "{safe_text}"'


def _build_window_prompt(
    window_blocks: list[AIEditBlock],
    aggressiveness: str = "balanced",
    edit_note: str = "",
    spoken_lang: str = "auto",
) -> str:
    agg_key = aggressiveness if aggressiveness in AGGRESSIVENESS_MAX_DROP else "balanced"
    lines = [
        f"Spoken language: {spoken_lang}",
        _AGGRESSIVENESS_GUIDES[agg_key],
        _UNIVERSAL_DECISION_RULES,
    ]
    note = edit_note.strip()
    if note:
        lines.append(
            f"User edit note (ABSOLUTE OVERRIDE PRIORITY over all general rules above): {note}\n"
            "CRITICAL NOTE RULE: This custom user instruction strictly overrides default pacing/topic weights. "
            "Protection phrases in the note (e.g. 'atma', 'koru', 'elleme', "
            "'kırpma', 'tut', 'keep', \"don't drop\") mean matching blocks MUST BE KEPT — NEVER drop "
            'them with reason "user_note". Only use reason "user_note" for blocks the user explicitly asked to remove/skip.'
        )
    lines.append(
        "Return ONLY JSON listing blocks to DROP. Leave good/uncertain blocks out of drops.\n"
        "Blocks:"
    )
    for blk in window_blocks:
        lines.append(_format_block_line(blk))
    return "\n".join(lines)


def _build_block_windows(
    blocks: list[AIEditBlock],
    window_size: int,
    overlap: int = 5,
) -> list[tuple[int, int]]:
    n = len(blocks)
    if n == 0:
        return []
    win = max(1, int(window_size))
    ov = max(0, min(win - 1, int(overlap)))
    if n <= win:
        return [(0, n)]
    step = max(1, win - ov)
    windows: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(n, start + win)
        windows.append((start, end))
        if end >= n:
            break
        start += step
    return windows


def build_ai_edit_blocks(
    analysis_data: dict[str, Any],
    min_block_sec: float = 8.0,
    max_block_sec: float = 28.0,
    max_words: int = 90,
    pause_split_sec: float = 2.5,
    aggressiveness: str = "balanced",
    reaction_silence_threshold_sec: float | None = None,
    reaction_preroll_sec: float | None = None,
) -> list[AIEditBlock]:
    """Chunk Whisper word timestamps into macro ~20-30s natural thought blocks
    without splitting on short breath pauses (< 2.5s), bridge Phase 2-a reaction pre-roll
    (8+ s silence -> profile-matched 3.0-4.5s pre-roll with record-start guard), and add
    2-layer game action protection ONLY when a dedicated game audio track exists
    (mikrofon_kanal_no != oyun_kanal_no), including rolling transient delta peaks.
    """
    ses_info = analysis_data.get("ses_kanallari") or {}
    mic_no = int(ses_info.get("mikrofon_kanal_no", 1))
    game_no = int(ses_info.get("oyun_kanal_no", 1))
    has_separate_game_track = mic_no != game_no

    duration_sec = float((analysis_data.get("video_bilgisi") or {}).get("sure_sn") or 0.0)
    game_energy = analysis_data.get("oyun_enerji") or {}
    game_seconds = game_energy.get("saniye_bazli") or []
    percentiles = game_energy.get("yuzdelikler") or {}
    p90_peak = float((percentiles.get("peak_100ms_dbfs") or {}).get("p90", -34.68))
    p90_rms = float((percentiles.get("rms_dbfs") or {}).get("p90", -38.94))

    peak_sec_set: set[int] = set()
    mid_sec_set: set[int] = set()
    if has_separate_game_track:
        for row in game_seconds:
            sec = int(row["saniye"])
            peak_db = float(row.get("peak_100ms_dbfs", -90.0))
            rms_db = float(row.get("rms_dbfs", -90.0))
            if row.get("aksiyon_piki"):
                peak_sec_set.add(sec)
            elif peak_db > ACTIVE_SIGNAL_FLOOR_DB and (
                peak_db >= p90_peak or rms_db >= p90_rms
            ):
                mid_sec_set.add(sec)

    transcript_info = analysis_data.get("transkript") or {}
    raw_words = transcript_info.get("kelimeler") or []
    transcript_lang = str(transcript_info.get("dil") or "auto")
    words = _filter_whisper_words(raw_words, [], language=transcript_lang)
    words.sort(key=lambda w: (float(w["baslangic"]), float(w["bitis"])))

    if words and duration_sec <= 0.0:
        duration_sec = float(words[-1]["bitis"])

    # Optional speaker-source intervals (no extra Whisper cost; gracefully skipped on legacy caches)
    mic_sil = analysis_data.get("mic_sessizlikler")
    sec_sil = analysis_data.get("ikincil_sessizlikler")
    mic_active: list[tuple[float, float]] = []
    sec_active: list[tuple[float, float]] = []
    has_speaker_split = isinstance(mic_sil, dict) and isinstance(sec_sil, dict)
    if has_speaker_split:
        span_dur = duration_sec if duration_sec > 0 else (float(words[-1]["bitis"]) if words else 0.0)
        mic_active = silences_to_speech_intervals(mic_sil, span_dur)
        sec_active = silences_to_speech_intervals(sec_sil, span_dur)

    def _overlaps_intervals(s: float, e: float, intervals: list[tuple[float, float]]) -> bool:
        return any(ib < e and ie > s for ib, ie in intervals)

    def _speaker_label(s: float, e: float) -> str:
        if not has_speaker_split:
            return ""
        m_on = _overlaps_intervals(s, e, mic_active)
        d_on = _overlaps_intervals(s, e, sec_active)
        if m_on and d_on:
            return "both"
        if m_on:
            return "mic"
        if d_on:
            return "discord"
        return ""

    speech_groups: list[list[dict[str, Any]]] = []
    if words:
        cur: list[dict[str, Any]] = [words[0]]
        for w in words[1:]:
            w_start = float(w["baslangic"])
            w_end = float(w["bitis"])
            cur_start = float(cur[0]["baslangic"])
            cur_end = float(cur[-1]["bitis"])
            gap = w_start - cur_end
            cur_dur = cur_end - cur_start
            proj_dur = w_end - cur_start
            proj_words = len(cur) + 1

            # Never break thoughts on short breaths (< pause_split_sec = 2.5s)
            should_split = (
                gap >= pause_split_sec
                or proj_dur > max_block_sec
                or proj_words > max_words
                or (
                    cur_dur >= max(min_block_sec, 20.0)
                    and gap >= 0.4
                    and _is_sentence_end_token(str(cur[-1].get("kelime", "")))
                )
            )
            if should_split:
                speech_groups.append(cur)
                cur = [w]
            else:
                cur.append(w)
        if cur:
            speech_groups.append(cur)

    # Merge tiny orphan speech blocks (<1.2s and <4 words) into nearby neighbor
    if len(speech_groups) > 1:
        merged_groups: list[list[dict[str, Any]]] = []
        i = 0
        while i < len(speech_groups):
            grp = speech_groups[i]
            g_start = float(grp[0]["baslangic"])
            g_end = float(grp[-1]["bitis"])
            is_tiny = (g_end - g_start) < 1.2 and len(grp) < 4
            if is_tiny and merged_groups:
                prev = merged_groups[-1]
                prev_gap = g_start - float(prev[-1]["bitis"])
                prev_combined = g_end - float(prev[0]["baslangic"])
                if prev_gap <= 0.6 and prev_combined <= max_block_sec + 2.0:
                    merged_groups[-1] = prev + grp
                    i += 1
                    continue
            if is_tiny and (i + 1) < len(speech_groups):
                nxt = speech_groups[i + 1]
                nxt_gap = float(nxt[0]["baslangic"]) - g_end
                nxt_combined = float(nxt[-1]["bitis"]) - g_start
                if nxt_gap <= 0.6 and nxt_combined <= max_block_sec + 2.0:
                    speech_groups[i + 1] = grp + nxt
                    i += 1
                    continue
            merged_groups.append(grp)
            i += 1
        speech_groups = merged_groups

    def _speech_action_level(start_s: float, end_s: float) -> str:
        if not has_separate_game_track:
            return "low"
        lo = int(start_s)
        hi = int(end_s)
        for sec in range(lo, hi + 1):
            if sec in peak_sec_set:
                return "high"
        for sec in range(lo, hi + 1):
            if sec in mid_sec_set:
                return "mid"
        return "low"

    blocks: list[AIEditBlock] = []
    speech_ranges: list[tuple[float, float]] = []
    for grp in speech_groups:
        if not grp:
            continue
        b_start = round(float(grp[0]["baslangic"]), 3)
        b_end = round(max(b_start + 0.05, float(grp[-1]["bitis"])), 3)
        txt = _text_preview(grp, limit=400)
        speech_ranges.append((b_start, b_end))
        blocks.append(
            AIEditBlock(
                block_id=0,
                start_sec=b_start,
                end_sec=b_end,
                text=txt,
                word_count=len(grp),
                locked_action=False,
                action_level=_speech_action_level(b_start, b_end),
                has_speech=True,
                speaker_source=_speaker_label(b_start, b_end),
                raw_start_sec=b_start,
            )
        )

    # Layer 1 protection: insert LOCKED_ACTION blocks for non-speech game peaks
    if has_separate_game_track and peak_sec_set:
        def _covered_by_speech(sec: int) -> bool:
            s_mid = sec + 0.5
            return any((sb - 0.2) <= s_mid <= (se + 0.2) for sb, se in speech_ranges)

        unspeech_peaks = sorted(s for s in peak_sec_set if not _covered_by_speech(s))
        if unspeech_peaks:
            spans: list[list[float]] = [[float(unspeech_peaks[0]), float(unspeech_peaks[0] + 1)]]
            for sec in unspeech_peaks[1:]:
                if float(sec) - spans[-1][1] <= 3.0:
                    spans[-1][1] = float(sec + 1)
                else:
                    spans.append([float(sec), float(sec + 1)])

            max_t = duration_sec if duration_sec > 0 else (max(unspeech_peaks) + 3.0)
            for ps, pe in spans:
                cand_start = max(0.0, ps - 5.5)
                cand_end = min(max_t, pe + 2.5)
                # Clamp to non-overlapping gap between speech blocks
                for sb, se in speech_ranges:
                    if se <= ps and se > cand_start:
                        cand_start = se
                    if sb >= pe and sb < cand_end:
                        cand_end = sb
                if (cand_end - cand_start) >= 0.5:
                    blocks.append(
                        AIEditBlock(
                            block_id=0,
                            start_sec=round(cand_start, 3),
                            end_sec=round(cand_end, 3),
                            text="[LOCKED: GAME ACTION]",
                            word_count=0,
                            locked_action=True,
                            action_level="high",
                            has_speech=False,
                            raw_start_sec=round(cand_start, 3),
                        )
                    )

    # Bridge Rough Cut Phase 2-a Reaction Pre-Roll (rescues silent focus/aiming before post-silence reactions;
    # preserves record-start first-segment guard and clamps safely against prior speech/action blocks)
    blocks.sort(
        key=lambda b: (
            b.speech_start_sec if b.has_speech and not b.locked_action else b.start_sec,
            b.start_sec,
            b.end_sec,
        )
    )
    cut_profile_key = AI_AGGRESSIVENESS_TO_CUT_PROFILE.get(aggressiveness, "balanced")
    def_thresh, def_preroll = resolve_profile_reaction_params(cut_profile_key)
    eff_thresh = (
        def_thresh
        if reaction_silence_threshold_sec is None
        else max(0.0, float(reaction_silence_threshold_sec))
    )
    eff_preroll = (
        def_preroll
        if reaction_preroll_sec is None
        else max(0.0, float(reaction_preroll_sec))
    )
    if blocks and eff_preroll > 0.0:
        candidate_segments = [
            RoughCutCandidateSegment(
                start_sec=blk.start_sec,
                end_sec=blk.end_sec,
                kind="speech" if blk.has_speech and not blk.locked_action else "action",
                raw_start_sec=blk.speech_start_sec,
                raw_end_sec=blk.end_sec,
            )
            for blk in blocks
        ]
        preroll_res = apply_reaction_preroll(
            candidate_segments,
            reaction_silence_threshold_sec=eff_thresh,
            reaction_preroll_sec=eff_preroll,
            min_bound_sec=0.0,
            max_bound_sec=None,
        )
        if len(preroll_res.intervals) == len(blocks):
            for blk, (new_s, new_e) in zip(blocks, preroll_res.intervals):
                blk.start_sec = round(new_s, 3)
                blk.end_sec = round(new_e, 3)
        if preroll_res.triggered_count > 0:
            video_name = str(analysis_data.get("video_adi") or "unknown")
            _log_ai_edit(
                f"reaction_preroll video={video_name} agg={aggressiveness} "
                f"triggered={preroll_res.triggered_count} rescued_sec={preroll_res.rescued_sec:.2f}"
            )

    blocks.sort(key=lambda b: (b.start_sec, b.end_sec))
    for idx, blk in enumerate(blocks, start=1):
        blk.block_id = idx
    return blocks


def _cap_drops_to_ratio(
    blocks: list[AIEditBlock],
    dropped_ids: dict[int, str],
    max_ratio: float,
) -> tuple[dict[int, str], int]:
    """Deterministically cap dropped speech duration to <= `max_ratio` of unlocked speech duration.
    Restores lowest-priority drops first (action:high -> off_topic -> dead_air -> filler -> user_note -> retake).
    """
    block_map = {b.block_id: b for b in blocks}
    clean_drops = {
        bid: reason
        for bid, reason in dropped_ids.items()
        if bid in block_map and not block_map[bid].locked_action and block_map[bid].has_speech
    }

    unlocked_dur = sum(b.duration_sec for b in blocks if not b.locked_action and b.has_speech)
    if unlocked_dur <= 0.0:
        return {}, 0

    max_drop_dur = unlocked_dur * max(0.0, float(max_ratio))
    dropped_dur = sum(block_map[bid].duration_sec for bid in clean_drops)
    if dropped_dur <= max_drop_dur + 1e-9:
        return clean_drops, 0

    def _restore_priority(bid: int) -> tuple[int, int, int, float]:
        blk = block_map[bid]
        reason = clean_drops[bid]
        high_act_first = 0 if blk.action_level == "high" else 1
        reason_rank = _REASON_RESTORE_ORDER.get(reason, 2)
        mid_act_first = 0 if blk.action_level == "mid" else 1
        return (high_act_first, reason_rank, mid_act_first, blk.start_sec)

    restored = 0
    for bid in sorted(list(clean_drops.keys()), key=_restore_priority):
        if dropped_dur <= max_drop_dur + 1e-9:
            break
        dropped_dur -= block_map[bid].duration_sec
        del clean_drops[bid]
        restored += 1

    return clean_drops, restored


def _parse_window_drops(
    content_str: str,
    window_blocks: list[AIEditBlock],
) -> tuple[dict[int, str], bool]:
    """Parse LLM JSON response into {block_id: reason}. Returns (drops, was_soft_capped).
    When a valid response exceeds 85% of unlocked speech duration, deterministically soft-caps
    the window down to 78% via `_cap_drops_to_ratio` instead of discarding all cuts.
    """
    cleaned = strip_think_blocks(content_str) or '{"drops": []}'
    parsed = json.loads(cleaned)
    if isinstance(parsed, dict):
        raw_items = parsed.get("drops", [])
    elif isinstance(parsed, list):
        raw_items = parsed
    else:
        raise ValueError("LLM response must be a JSON object with 'drops' list.")

    if not isinstance(raw_items, list):
        raise ValueError("'drops' field must be a list.")

    win_map = {b.block_id: b for b in window_blocks}
    drops: dict[int, str] = {}
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw_id = item.get("id")
        if raw_id is None:
            continue
        try:
            bid = int(raw_id)
        except (TypeError, ValueError):
            continue
        blk = win_map.get(bid)
        if blk is None or blk.locked_action or not blk.has_speech:
            continue
        reason = str(item.get("reason") or "filler").strip().lower()
        if reason not in VALID_DROP_REASONS:
            reason = "filler"
        drops[bid] = reason

    unlocked_dur = sum(b.duration_sec for b in window_blocks if not b.locked_action and b.has_speech)
    if unlocked_dur > 0.0:
        dropped_dur = sum(win_map[bid].duration_sec for bid in drops)
        if (dropped_dur / unlocked_dur) > WINDOW_ANOMALY_TRIGGER_RATIO:
            capped_drops, _ = _cap_drops_to_ratio(window_blocks, drops, WINDOW_SOFT_CAP_RATIO)
            return capped_drops, True
    return drops, False


def _resolve_overlap_votes(
    votes_by_id: dict[int, list[str | None]],
) -> dict[int, str]:
    """Resolve per-block votes across overlapping windows:
    - Later window 'retake' decision always wins.
    - Unanimous drop across all valid covering windows wins (uses latest reason).
    - Any other disagreement defaults to the safe side (keep).
    """
    resolved: dict[int, str] = {}
    for bid, votes in votes_by_id.items():
        if not votes:
            continue
        if len(votes) == 1:
            if votes[0] is not None:
                resolved[bid] = votes[0]
            continue
        last_dec = votes[-1]
        if last_dec == "retake":
            resolved[bid] = "retake"
        elif all(v is not None for v in votes):
            resolved[bid] = last_dec  # type: ignore[assignment]
        # else: conflict where later decision is not 'retake' -> safe keep
    return resolved


def _enforce_drop_cap(
    blocks: list[AIEditBlock],
    dropped_ids: dict[int, str],
    aggressiveness: str,
) -> tuple[dict[int, str], int]:
    """Enforce profile-based maximum drop ratio (light 30%, balanced 50%, strict 70%).
    Restores lowest-priority drops first (action:high first, then off_topic/dead_air/filler,
    retaining retake/user_note drops longest).
    """
    agg_key = aggressiveness if aggressiveness in AGGRESSIVENESS_MAX_DROP else "balanced"
    max_ratio = AGGRESSIVENESS_MAX_DROP[agg_key]
    return _cap_drops_to_ratio(blocks, dropped_ids, max_ratio)


def _apply_dialogue_island_guard(
    blocks: list[AIEditBlock],
    dropped_ids: dict[int, str],
    min_run_blocks: int = 2,
    min_run_sec: float = 15.0,
) -> dict[int, str]:
    """Cancel isolated single-block 'off_topic' / 'dead_air' drops (<2 blocks and <15s)
    flanked on both sides by kept speech blocks. 'retake', 'filler', and 'user_note' are exempt.
    """
    guarded = dict(dropped_ids)
    n = len(blocks)
    i = 0
    while i < n:
        blk = blocks[i]
        reason = guarded.get(blk.block_id)
        if reason not in ("off_topic", "dead_air"):
            i += 1
            continue
        j = i
        while j < n and guarded.get(blocks[j].block_id) in ("off_topic", "dead_air"):
            j += 1
        run = blocks[i:j]
        run_dur = sum(b.duration_sec for b in run)
        has_left_kept = (
            i > 0 and blocks[i - 1].has_speech and blocks[i - 1].block_id not in guarded
        )
        has_right_kept = (
            j < n and blocks[j].has_speech and blocks[j].block_id not in guarded
        )
        if len(run) < min_run_blocks and run_dur < min_run_sec and has_left_kept and has_right_kept:
            for b in run:
                guarded.pop(b.block_id, None)
        i = j
    return guarded


_NOISE_OR_MIC_CHECK_TOKENS: frozenset[str] = frozenset(
    {
        "ee", "eee", "ıı", "ııı", "ii", "iii", "uh", "um", "hmm", "hm",
        "ah", "oh", "eh", "uff", "of", "şey", "sey", "alo", "alooo",
        "ses", "deneme", "test", "kontrol", "ta", "ra", "dı", "rı",
        "da", "la", "na", "bir", "iki", "uc", "üç",
    }
)

_INTRO_NOTE_TARGETS: tuple[str, ...] = (
    "giriş", "giris", "açılış", "acilis", "selamlama",
    "başlangıç", "baslangic", "ilk blok", "ilk kısım", "ilk kisim",
    "intro", "opening", "greeting",
)

_OUTRO_NOTE_TARGETS: tuple[str, ...] = (
    "kapanış", "kapanis", "veda", "son blok", "son kısım", "son kisim",
    "bitiş", "bitis", "outro", "ending", "closing", "sign-off", "signoff",
)

_NOTE_PROTECT_CUES: tuple[str, ...] = (
    "atma", "kesme", "silme", "kırpma", "kirpma", "eleme",
    "çıkarma", "cikarma", "kaldırma", "kaldirma", "geçme", "gecme",
    "atlama", "koru", "tut", "elleme", "kalsın", "kalsin", "bırak", "birak",
    "keep", "preserve", "protect", "don't", "dont", "do not", "never",
)

_NOTE_DROP_VERBS_RE = re.compile(
    r"\b(?:"
    r"at(?:ın|in|alım|alim|sın|sin|abilir\w*)?|"
    r"kes(?:in|elim|sin|ebilir\w*)?|"
    r"sil(?:in|elim|sin|ebilir\w*)?|"
    r"kırp\w*|kirp\w*|eley\w*|ele|"
    r"çıkar\w*|cikar\w*|kaldır\w*|kaldir\w*|"
    r"geç(?:in|elim|sin|ebilir\w*)?|gec(?:in|elim|sin|ebilir\w*)?|"
    r"atla(?:yın|yin|yalım|yalim|sın|sin)?|"
    r"drop\w*|remov\w*|skip\w*|cut|trim\w*|delet\w*"
    r")\b",
    flags=re.IGNORECASE | re.UNICODE,
)

_OUTRO_FAREWELL_CUES: tuple[str, ...] = (
    "görüşürüz", "gorusuruz", "hoşça kalın", "hosca kalin",
    "kendinize iyi bakın", "kendinize iyi bakin",
    "izlediğiniz için", "izlediginiz icin", "abone ol",
    "bir sonraki videoda", "sonraki videoda", "bu videoluk",
    "bugünlük bu kadar", "bugunluk bu kadar",
    "thanks for watching", "see you", "next video", "take care", "bye",
)

_QUEUE_OR_META_WAIT_CUES: tuple[str, ...] = (
    "eşleştirme", "eslestirme", "kuyruk", "maç arıyor", "mac ariyor",
    "sıra bekliyor", "sira bekliyor", "menüde", "menude", "lobide",
    "bir maç daha", "bir mac daha", "bir posta daha",
    "bir şeyler çıkarsa", "bir seyler cikarsa",
    "kaydı kapat", "kaydi kapat", "kaydı durdur", "kaydi durdur",
    "matchmaking", "in queue", "waiting for match", "stop recording",
)


def _tokenize_speech_words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", (text or "").lower(), flags=re.UNICODE)


def _is_meaningful_speech_block(blk: AIEditBlock) -> bool:
    """Return True for a valid opening/closing speech block (rejecting brief 'ee/alo' mic checks or humming)."""
    if not blk.has_speech or blk.locked_action:
        return False
    spoken_dur = max(0.0, blk.end_sec - blk.speech_start_sec)
    tokens = _tokenize_speech_words(blk.text)
    eff_words = max(int(blk.word_count), len(tokens))
    if spoken_dur < 1.2 or eff_words < 3:
        return False
    if tokens:
        non_noise = [t for t in tokens if t not in _NOISE_OR_MIC_CHECK_TOKENS and len(t) > 1]
        if not non_noise:
            return False
        if len(tokens) <= 4 and len(non_noise) < 2 and int(blk.word_count) <= 4:
            return False
    return True


def _note_requests_section_drop(edit_note: str, target_cues: tuple[str, ...]) -> bool:
    """Return True only when the user's custom edit note explicitly asks to drop/skip the section."""
    note = (edit_note or "").strip().lower()
    if not note:
        return False
    clauses = re.split(
        r"[,;.\n!]+|\b(?:ama|fakat|ancak|yalnız|yalniz|but|while|whereas)\b",
        note,
        flags=re.IGNORECASE | re.UNICODE,
    )
    for raw_clause in clauses:
        clause = raw_clause.strip()
        if not clause or not any(cue in clause for cue in target_cues):
            continue
        if any(prot in clause for prot in _NOTE_PROTECT_CUES):
            continue
        if _NOTE_DROP_VERBS_RE.search(clause):
            return True
    return False


def _is_same_take_restart(
    first_blk: AIEditBlock,
    next_blk: AIEditBlock,
    dropped_ids: dict[int, str],
) -> bool:
    """Allow Take 1 to stay dropped ONLY when marked 'retake' and an immediately following kept block
    restarts with the same opening words."""
    if dropped_ids.get(first_blk.block_id) != "retake" or next_blk.block_id in dropped_ids:
        return False
    if (next_blk.speech_start_sec - first_blk.end_sec) > 12.0:
        return False
    t1 = [t for t in _tokenize_speech_words(first_blk.text) if t not in _NOISE_OR_MIC_CHECK_TOKENS]
    t2 = [t for t in _tokenize_speech_words(next_blk.text) if t not in _NOISE_OR_MIC_CHECK_TOKENS]
    return len(t1) >= 2 and len(t2) >= 2 and t1[:2] == t2[:2]


def _has_farewell_cue(blk: AIEditBlock) -> bool:
    low = (blk.text or "").lower()
    return any(cue in low for cue in _OUTRO_FAREWELL_CUES)


def _is_queue_or_meta_waiting_outro(blk: AIEditBlock) -> bool:
    """Detect trailing matchmaking queue / menu waiting rambles that should not be locked as outros."""
    low = (blk.text or "").lower()
    has_farewell = _has_farewell_cue(blk)
    if any(cue in low for cue in _QUEUE_OR_META_WAIT_CUES) and not has_farewell:
        return True
    spoken_dur = max(0.05, blk.end_sec - blk.speech_start_sec)
    tokens = _tokenize_speech_words(blk.text)
    eff_words = max(int(blk.word_count), len(tokens))
    wps = eff_words / spoken_dur
    if not has_farewell and ((spoken_dur > 22.0 and wps < 0.65) or spoken_dur > 32.0):
        return True
    return False


def protect_intro_outro(
    blocks: list[AIEditBlock],
    dropped_ids: dict[int, str],
    edit_note: str = "",
    video_duration_sec: float | None = None,
) -> dict[int, str]:
    """Deterministically keep the first valid opening speech block (intro/greeting/topic hook)
    and the last valid closing speech block (unless it is a long queue/menu wait), even in STRICT mode.
    Relaxes the intro or outro lock only when `edit_note` explicitly asks to drop/skip it.
    Compatible with both 'cut' and 'disable' output modes.
    """
    protected = dict(dropped_ids)
    speech_blocks = [b for b in blocks if b.has_speech and not b.locked_action]
    if not speech_blocks or not protected:
        return protected

    intro_idx: int | None = None
    if not _note_requests_section_drop(edit_note, _INTRO_NOTE_TARGETS):
        for idx, cand in enumerate(speech_blocks[:3]):
            if cand.speech_start_sec > 90.0:
                break
            if not _is_meaningful_speech_block(cand):
                continue
            intro_idx = idx
            if cand.block_id in protected:
                has_clean_retake_next = (
                    (idx + 1) < len(speech_blocks)
                    and _is_meaningful_speech_block(speech_blocks[idx + 1])
                    and _is_same_take_restart(cand, speech_blocks[idx + 1], protected)
                )
                if not has_clean_retake_next:
                    protected.pop(cand.block_id, None)
            break

    if len(speech_blocks) >= 2 and not _note_requests_section_drop(edit_note, _OUTRO_NOTE_TARGETS):
        last_speech_end = speech_blocks[-1].end_sec
        meaningful_tail_indices = [
            idx
            for idx in range(len(speech_blocks) - 1, max(-1, len(speech_blocks) - 4), -1)
            if idx != intro_idx
            and (last_speech_end - speech_blocks[idx].end_sec) <= 45.0
            and _is_meaningful_speech_block(speech_blocks[idx])
        ]
        for pos, idx in enumerate(meaningful_tail_indices[:2]):
            cand = speech_blocks[idx]
            if (
                video_duration_sec is not None
                and video_duration_sec > 0.0
                and (video_duration_sec - cand.end_sec) > 120.0
                and not _has_farewell_cue(cand)
            ):
                continue
            if _is_queue_or_meta_waiting_outro(cand):
                continue
            # Only fall back to second-to-last meaningful block when it carries an explicit farewell
            if pos > 0 and not _has_farewell_cue(cand):
                break
            protected.pop(cand.block_id, None)
            break

    return protected


def _finalize_selection(
    blocks: list[AIEditBlock],
    votes_by_id: dict[int, list[str | None]],
    aggressiveness: str,
    engine: str,
    windows_total: int,
    windows_processed: int,
    windows_kept_failsafe: int,
    anomaly_windows_rejected: int,
    window_soft_capped_count: int = 0,
    last_error: str = "",
    edit_note: str = "",
) -> AIEditSelection:
    raw_drops = _resolve_overlap_votes(votes_by_id)
    island_drops = _apply_dialogue_island_guard(blocks, raw_drops)
    bookend_drops = protect_intro_outro(blocks, island_drops, edit_note=edit_note)
    final_drops, restored = _enforce_drop_cap(blocks, bookend_drops, aggressiveness)
    _log_ai_edit(
        f"done engine={engine} agg={aggressiveness} blocks={len(blocks)} "
        f"drops={len(final_drops)} win_ok={windows_processed}/{windows_total} "
        f"failsafe={windows_kept_failsafe} anomaly={anomaly_windows_rejected} "
        f"soft_cap={window_soft_capped_count} restored={restored}"
    )
    return AIEditSelection(
        blocks=blocks,
        dropped_ids=final_drops,
        windows_total=windows_total,
        windows_processed=windows_processed,
        windows_kept_failsafe=windows_kept_failsafe,
        anomaly_windows_rejected=anomaly_windows_rejected,
        window_soft_capped_count=window_soft_capped_count,
        capped_restored_count=restored,
        engine=engine,
        last_error=last_error,
    )


def select_drops_ollama(
    blocks: list[AIEditBlock],
    aggressiveness: str = "balanced",
    edit_note: str = "",
    model_name: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = "http://127.0.0.1:11434",
    spoken_lang: str = "auto",
    vram_gb: float | None = None,
    window_size: int = 35,
    overlap: int = 5,
    timeout_sec: int = 240,
    progress_callback: Callable[[float], None] | None = None,
) -> AIEditSelection:
    """Run windowed drop selection against local Ollama (top-level think=False, VRAM-scaled num_ctx,
    keep_alive='5m' across windows, and guaranteed keep_alive=0 unload in finally).
    """
    windows = _build_block_windows(blocks, window_size=window_size, overlap=overlap)
    votes_by_id: dict[int, list[str | None]] = {b.block_id: [] for b in blocks}
    windows_processed = 0
    windows_kept_failsafe = 0
    anomaly_rejected = 0
    window_soft_capped = 0
    ollama_options = build_ollama_options(vram_gb=vram_gb)
    did_attempt = False

    try:
        for w_idx, (w_start, w_end) in enumerate(windows):
            check_cancelled("ai_edit_ollama")
            win_blocks = blocks[w_start:w_end]
            prompt = _build_window_prompt(
                win_blocks,
                aggressiveness=aggressiveness,
                edit_note=edit_note,
                spoken_lang=spoken_lang,
            )
            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "format": OLLAMA_AI_EDIT_SCHEMA,
                "stream": False,
                "think": False,
                "keep_alive": "5m",
                "options": ollama_options,
            }
            did_attempt = True
            req = urllib.request.Request(
                f"{base_url.rstrip('/')}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    raw_body = resp.read().decode("utf-8")
                check_cancelled("ai_edit_ollama")
                resp_data = json.loads(raw_body)
                content_str = (resp_data.get("message") or {}).get("content") or '{"drops": []}'
                drops, was_soft_capped = _parse_window_drops(content_str, win_blocks)
            except OperationCancelled:
                raise
            except TimeoutError:
                windows_kept_failsafe += 1
                _log_ai_edit(f"ollama_timeout win={w_idx + 1}/{len(windows)}")
                if progress_callback is not None:
                    progress_callback((w_idx + 1) / len(windows))
                continue
            except (urllib.error.URLError, OSError) as exc:
                remaining = len(windows) - w_idx
                windows_kept_failsafe += remaining
                _log_ai_edit(f"ollama_conn_err win={w_idx + 1}/{len(windows)} err={exc}")
                break
            except (json.JSONDecodeError, ValueError) as exc:
                windows_kept_failsafe += 1
                _log_ai_edit(f"ollama_json_err win={w_idx + 1}/{len(windows)} err={exc}")
                if progress_callback is not None:
                    progress_callback((w_idx + 1) / len(windows))
                continue

            if was_soft_capped:
                window_soft_capped += 1
                _log_ai_edit(
                    f"ollama_window_soft_cap win={w_idx + 1}/{len(windows)} kept_drops={len(drops)}"
                )
            windows_processed += 1
            for blk in win_blocks:
                votes_by_id[blk.block_id].append(drops.get(blk.block_id))

            if progress_callback is not None:
                progress_callback((w_idx + 1) / len(windows))
    finally:
        if did_attempt:
            unload_ollama_model(model_name, base_url=base_url)

    return _finalize_selection(
        blocks=blocks,
        votes_by_id=votes_by_id,
        aggressiveness=aggressiveness,
        engine="ollama",
        windows_total=len(windows),
        windows_processed=windows_processed,
        windows_kept_failsafe=windows_kept_failsafe,
        anomaly_windows_rejected=anomaly_rejected,
        window_soft_capped_count=window_soft_capped,
        edit_note=edit_note,
    )


def select_drops_gemini(
    blocks: list[AIEditBlock],
    api_key: str,
    aggressiveness: str = "balanced",
    edit_note: str = "",
    model_name: str = DEFAULT_GEMINI_MODEL,
    spoken_lang: str = "auto",
    window_size: int = 320,
    overlap: int = 8,
    rate_limit_wait_sec: float = 15.0,
    progress_callback: Callable[[float], None] | None = None,
) -> AIEditSelection:
    """Run large-window drop selection against Google Gemini API (Free Tier friendly).
    Uses wide windows (320 blocks / 8 overlap -> ~1-2 requests for 100-min video),
    429 backoff + retry, model rotation across working Flash IDs, and clear error logging
    without ever silently falling back to Ollama.
    """
    windows = _build_block_windows(blocks, window_size=window_size, overlap=overlap)
    votes_by_id: dict[int, list[str | None]] = {b.block_id: [] for b in blocks}

    if not api_key or not api_key.strip():
        _log_ai_edit("gemini_missing_key")
        raise GeminiAPIError("missing_key", "Gemini API key is missing.")

    try:
        from google import genai
        from google.genai import types
        from pydantic import BaseModel, Field

        class DropItemSchema(BaseModel):
            id: int = Field(description="Block ID to drop")
            reason: str = Field(
                description="One of: retake, filler, dead_air, off_topic, user_note"
            )

        class DropResponseSchema(BaseModel):
            drops: list[DropItemSchema]

        client = genai.Client(
            api_key=api_key.strip(),
            http_options=types.HttpOptions(timeout=180_000),
        )
    except Exception as exc:
        err_msg = f"Gemini client init failed: {exc}"
        _log_ai_edit(f"gemini_init_err err={exc}")
        raise GeminiAPIError("init", err_msg) from exc

    candidate_models = build_gemini_candidate_models(model_name)

    windows_processed = 0
    windows_kept_failsafe = 0
    anomaly_rejected = 0
    window_soft_capped = 0
    last_error = ""
    saw_quota_error = False

    for w_idx, (w_start, w_end) in enumerate(windows):
        check_cancelled("ai_edit_gemini")
        win_blocks = blocks[w_start:w_end]
        prompt = _build_window_prompt(
            win_blocks,
            aggressiveness=aggressiveness,
            edit_note=edit_note,
            spoken_lang=spoken_lang,
        )
        response = None
        succeeded_model = ""
        last_win_err = ""
        for active_model in candidate_models:
            check_cancelled("ai_edit_gemini")
            for attempt in range(1, 3):
                check_cancelled("ai_edit_gemini")
                try:
                    response = client.models.generate_content(
                        model=active_model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=_SYSTEM_PROMPT,
                            response_mime_type="application/json",
                            response_schema=DropResponseSchema,
                            temperature=0.15,
                        ),
                    )
                    check_cancelled("ai_edit_gemini")
                    succeeded_model = active_model
                    break
                except OperationCancelled:
                    raise
                except Exception as err:
                    code = getattr(err, "code", None)
                    err_lower = str(err).lower()
                    err_summary = f"{type(err).__name__} code={code} {str(err)[:180]}"
                    if is_gemini_auth_error(err):
                        _log_ai_edit(
                            f"gemini_auth_err model={active_model} code={code} err={err_summary}"
                        )
                        raise GeminiAPIError(
                            "auth",
                            f"Gemini API key rejected ({active_model}): {str(err)[:160]}",
                        ) from err
                    if is_gemini_quota_error(err):
                        saw_quota_error = True
                        _log_ai_edit(
                            f"gemini_429 model={active_model} win={w_idx + 1}/{len(windows)} "
                            f"attempt={attempt} err={err_summary}"
                        )
                        last_win_err = f"Gemini 429 rate limit ({active_model}): {str(err)[:160]}"
                        if attempt < 2:
                            _sleep_cancellable(rate_limit_wait_sec, "ai_edit_gemini")
                        else:
                            break
                    elif code in {500, 502, 503, 504} or "timeout" in err_lower:
                        _log_ai_edit(
                            f"gemini_transient model={active_model} win={w_idx + 1}/{len(windows)} "
                            f"attempt={attempt} err={err_summary}"
                        )
                        last_win_err = err_summary
                        if attempt < 2:
                            _sleep_cancellable(min(3.0, rate_limit_wait_sec), "ai_edit_gemini")
                        else:
                            break
                    elif is_gemini_model_unavailable_error(err):
                        _log_ai_edit(
                            f"gemini_model_unavailable model={active_model} code={code} err={err_summary}"
                        )
                        last_win_err = f"Gemini model unavailable ({active_model}): {str(err)[:160]}"
                        break
                    else:
                        _log_ai_edit(f"gemini_err model={active_model} err={err_summary}")
                        last_win_err = err_summary
                        break
            if response is not None:
                break

        if response is None:
            windows_kept_failsafe += 1
            last_error = last_win_err or f"Gemini request failed for window {w_idx + 1}/{len(windows)}"
            _log_ai_edit(f"gemini_win_failed win={w_idx + 1}/{len(windows)} err={last_error}")
            if progress_callback is not None:
                progress_callback((w_idx + 1) / len(windows))
            continue

        _log_ai_edit(f"gemini_ok model={succeeded_model} win={w_idx + 1}/{len(windows)}")

        try:
            drops, was_soft_capped = _parse_window_drops((response.text or '{"drops": []}').strip(), win_blocks)
        except (json.JSONDecodeError, ValueError) as exc:
            windows_kept_failsafe += 1
            last_error = f"Gemini invalid JSON on window {w_idx + 1}/{len(windows)}: {exc}"
            _log_ai_edit(f"gemini_json_err win={w_idx + 1}/{len(windows)} err={exc}")
            if progress_callback is not None:
                progress_callback((w_idx + 1) / len(windows))
            continue

        if was_soft_capped:
            window_soft_capped += 1
            _log_ai_edit(
                f"gemini_window_soft_cap win={w_idx + 1}/{len(windows)} kept_drops={len(drops)}"
            )
        windows_processed += 1
        for blk in win_blocks:
            votes_by_id[blk.block_id].append(drops.get(blk.block_id))

        if progress_callback is not None:
            progress_callback((w_idx + 1) / len(windows))

        if w_idx + 1 < len(windows) and rate_limit_wait_sec > 0:
            _sleep_cancellable(min(1.0, rate_limit_wait_sec), "ai_edit_gemini")

    if windows and windows_processed == 0 and windows_kept_failsafe > 0:
        err_kind = "quota" if saw_quota_error else "models_failed"
        _log_ai_edit(f"gemini_all_windows_failed kind={err_kind} err={last_error}")
        raise GeminiAPIError(err_kind, last_error or "All Gemini windows failed.")

    return _finalize_selection(
        blocks=blocks,
        votes_by_id=votes_by_id,
        aggressiveness=aggressiveness,
        engine="gemini",
        windows_total=len(windows),
        windows_processed=windows_processed,
        windows_kept_failsafe=windows_kept_failsafe,
        anomaly_windows_rejected=anomaly_rejected,
        window_soft_capped_count=window_soft_capped,
        last_error=last_error,
        edit_note=edit_note,
    )


def run_ai_block_selection(
    blocks: list[AIEditBlock],
    engine: str = "ollama",
    aggressiveness: str = "balanced",
    edit_note: str = "",
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = "http://127.0.0.1:11434",
    gemini_api_key: str = "",
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    spoken_lang: str = "auto",
    progress_callback: Callable[[float], None] | None = None,
) -> AIEditSelection:
    """Dispatch block drop selection to Ollama or Gemini."""
    eng = (engine or "ollama").strip().lower()
    if eng == "gemini":
        return select_drops_gemini(
            blocks=blocks,
            api_key=gemini_api_key,
            aggressiveness=aggressiveness,
            edit_note=edit_note,
            model_name=gemini_model,
            spoken_lang=spoken_lang,
            progress_callback=progress_callback,
        )
    return select_drops_ollama(
        blocks=blocks,
        aggressiveness=aggressiveness,
        edit_note=edit_note,
        model_name=ollama_model,
        base_url=ollama_url,
        spoken_lang=spoken_lang,
        progress_callback=progress_callback,
    )


def build_ai_edit_plan(
    analysis_data: dict[str, Any],
    selection: AIEditSelection,
    output_plan_path: Path,
    output_mode: str = "cut",
    aggressiveness: str = "balanced",
    edit_note: str = "",
    merge_gap: float | None = None,
    pad_start: float = 0.45,
    pad_end: float = 0.55,
) -> dict[str, Any]:
    """Build and persist dedicated *_ai_edit_plan.json compatible with NLE exporters.
    Never modifies rough_analysis_*.json cache.
    """
    check_cancelled("ai_edit_plan")
    duration_sec = float((analysis_data.get("video_bilgisi") or {}).get("sure_sn") or 0.0)
    mode = "disable" if output_mode == "disable" else "cut"
    eff_merge_gap = (
        float(merge_gap)
        if merge_gap is not None
        else AGGRESSIVENESS_MERGE_GAP.get(aggressiveness, 3.5)
    )
    blocks = selection.blocks
    dropped_ids = {
        bid: reason
        for bid, reason in selection.dropped_ids.items()
        if any(b.block_id == bid and not b.locked_action for b in blocks)
    }

    clips: list[dict[str, Any]] = []

    def _emit_kept_clip(group: list[AIEditBlock], c_start: float, c_end: float) -> None:
        dur = round(c_end - c_start, 3)
        if dur <= 0.05:
            return
        has_action = any(b.locked_action or b.action_level == "high" for b in group)
        label = "Aksiyon" if has_action else "Anlatim"
        preview = " ".join(b.text for b in group if b.has_speech and b.text).strip()
        if len(preview) > 90:
            preview = preview[:87].rstrip() + "..."
        if any(b.locked_action for b in group) and not preview:
            reason = "Locked game action peak"
        elif has_action and preview:
            reason = f"Action + dialogue: \"{preview}\""
        elif preview:
            reason = f"AI kept: \"{preview}\""
        else:
            reason = "AI kept segment"
        clips.append(
            {
                "klip_no": len(clips) + 1,
                "start_sec": round(c_start, 3),
                "end_sec": round(c_end, 3),
                "sure_sn": dur,
                "baslangic_mm_ss": _mm_ss(c_start),
                "bitis_mm_ss": _mm_ss(c_end),
                "etiket": label,
                "sebep": reason,
                "disabled": False,
                "drop_reason": "",
                "block_ids": [b.block_id for b in group],
            }
        )

    def _emit_disabled_clip(blk: AIEditBlock, c_start: float, c_end: float, reason_code: str) -> None:
        dur = round(c_end - c_start, 3)
        if dur <= 0.05:
            return
        preview = blk.text.strip()
        if len(preview) > 70:
            preview = preview[:67].rstrip() + "..."
        note = f"{reason_code}: \"{preview}\"" if preview else reason_code
        clips.append(
            {
                "klip_no": len(clips) + 1,
                "start_sec": round(c_start, 3),
                "end_sec": round(c_end, 3),
                "sure_sn": dur,
                "baslangic_mm_ss": _mm_ss(c_start),
                "bitis_mm_ss": _mm_ss(c_end),
                "etiket": "AI-Eleme",
                "sebep": note,
                "disabled": True,
                "drop_reason": note,
                "block_ids": [blk.block_id],
            }
        )

    if blocks:
        def _group_padded_start(first_blk: AIEditBlock) -> float:
            if not first_blk.has_speech:
                return max(0.0, first_blk.start_sec)
            anchor_s = first_blk.speech_start_sec
            # Preserve full reaction pre-roll when start_sec already extends earlier than (anchor_s - pad_start)
            return max(0.0, min(first_blk.start_sec, anchor_s - pad_start))

        if mode == "cut":
            kept_blocks = [b for b in blocks if b.block_id not in dropped_ids]
            groups: list[list[AIEditBlock]] = []
            for blk in kept_blocks:
                if groups and (blk.start_sec - groups[-1][-1].end_sec) <= eff_merge_gap:
                    groups[-1].append(blk)
                else:
                    groups.append([blk])

            prev_end = 0.0
            for idx, grp in enumerate(groups):
                raw_s = _group_padded_start(grp[0])
                has_speech_end = grp[-1].has_speech
                raw_e = grp[-1].end_sec + (pad_end if has_speech_end else 0.0)
                if duration_sec > 0:
                    raw_e = min(duration_sec, raw_e)
                # Avoid overlapping previous clip or bleeding into next group's padding/preroll
                c_start = max(prev_end, raw_s)
                if idx + 1 < len(groups):
                    nxt_blk = groups[idx + 1][0]
                    nxt_raw_s = _group_padded_start(nxt_blk)
                    if raw_e > nxt_raw_s:
                        if nxt_blk.preroll_sec > 0:
                            raw_e = max(grp[-1].end_sec, nxt_raw_s)
                        else:
                            raw_e = 0.5 * (grp[-1].end_sec + nxt_blk.start_sec)
                c_end = max(c_start, raw_e)
                _emit_kept_clip(grp, c_start, c_end)
                prev_end = c_end
        else:
            # output_mode == "disable": merge consecutive kept blocks (bridging short gaps)
            # and keep ONLY LLM-dropped speech blocks as disabled=True; silent gaps are cut.
            cur_kept: list[AIEditBlock] = []
            prev_end = 0.0

            def _flush_kept(next_bound: float | None = None) -> None:
                nonlocal cur_kept, prev_end
                if not cur_kept:
                    return
                has_speech_end = cur_kept[-1].has_speech
                raw_s = _group_padded_start(cur_kept[0])
                raw_e = cur_kept[-1].end_sec + (pad_end if has_speech_end else 0.0)
                c_start = max(prev_end, raw_s)
                c_end = raw_e
                if duration_sec > 0:
                    c_end = min(duration_sec, c_end)
                if next_bound is not None:
                    c_end = min(c_end, next_bound)
                if c_end > c_start:
                    _emit_kept_clip(cur_kept, c_start, c_end)
                    prev_end = c_end
                cur_kept = []

            for blk in blocks:
                if blk.block_id in dropped_ids:
                    _flush_kept(next_bound=blk.start_sec)
                    c_start = max(prev_end, blk.start_sec)
                    c_end = blk.end_sec
                    if duration_sec > 0:
                        c_end = min(duration_sec, c_end)
                    if c_end > c_start:
                        _emit_disabled_clip(blk, c_start, c_end, dropped_ids[blk.block_id])
                        prev_end = c_end
                else:
                    if cur_kept and (blk.start_sec - cur_kept[-1].end_sec) <= eff_merge_gap:
                        cur_kept.append(blk)
                    else:
                        _flush_kept(next_bound=blk.start_sec)
                        cur_kept = [blk]
            _flush_kept()

    # Fallback: never export 0 clips on a non-empty video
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
                "sebep": "No AI edit blocks produced; full clip retained.",
                "disabled": False,
                "drop_reason": "",
                "block_ids": [],
            }
        )

    kept_dur = round(sum(c["sure_sn"] for c in clips if not c["disabled"]), 3)
    removed_total = round(max(0.0, duration_sec - kept_dur), 3)
    ses_src = analysis_data.get("ses_kanallari") or {}

    plan: dict[str, Any] = {
        "video_adi": analysis_data.get("video_adi", ""),
        "video_yolu": analysis_data.get("video_yolu", ""),
        "olusturulma_zamani": datetime.now(timezone.utc).isoformat(),
        "profil": aggressiveness,
        "output_mode": mode,
        "video_bilgisi": analysis_data.get("video_bilgisi", {}),
        "ses_kanallari": {
            "mikrofon_kanal_no": ses_src.get("mikrofon_kanal_no", 1),
            "oyun_kanal_no": ses_src.get("oyun_kanal_no", 1),
            "ikincil_konusma_kanal_no": ses_src.get("ikincil_konusma_kanal_no"),
            "miks_kanal_no": ses_src.get("miks_kanal_no"),
            "toplam_ses_akisi": len(ses_src.get("kanallar") or []),
        },
        "ozet": {
            "ham_sure_sn": round(duration_sec, 3),
            "ham_sure_dk": round(duration_sec / 60.0, 2),
            "kaba_kurgu_sure_sn": kept_dur,
            "kaba_kurgu_sure_dk": round(kept_dur / 60.0, 2),
            "atilan_toplam_sn": removed_total,
            "atilan_toplam_dk": round(removed_total / 60.0, 2),
            "kazanc_yuzde": round((removed_total / duration_sec) * 100.0, 1) if duration_sec > 0 else 0.0,
            "klip_sayisi": len(clips),
        },
        "ai_ozet": {
            "engine": selection.engine,
            "aggressiveness": aggressiveness,
            "output_mode": mode,
            "edit_note": edit_note.strip(),
            "toplam_blok": len(blocks),
            "elenen_blok": len(dropped_ids),
            "korunan_blok": len(blocks) - len(dropped_ids),
            "kilitli_aksiyon_blok": sum(1 for b in blocks if b.locked_action),
            "windows_total": selection.windows_total,
            "windows_processed": selection.windows_processed,
            "windows_kept_failsafe": selection.windows_kept_failsafe,
            "anomaly_windows_rejected": selection.anomaly_windows_rejected,
            "window_soft_capped_count": selection.window_soft_capped_count,
            "capped_restored_count": selection.capped_restored_count,
            "last_error": selection.last_error,
        },
        "klipler": clips,
    }

    output_plan_path.parent.mkdir(parents=True, exist_ok=True)
    output_plan_path.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return plan
