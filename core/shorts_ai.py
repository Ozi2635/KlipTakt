"""3-mode Shorts highlight selector (35-50s):
1) Local AI (Ollama - localhost:11434): 5-min chunks with 1-min overlap via JSON Schema
2) Google Gemini API (Optional): google-genai structured JSON with fallback model rotation
3) Fast Mode (No AI): Zero extra VRAM / zero API; speech density + audio energy peak scoring
Also provides GPU/VRAM hardware inspection and Ollama management for the Shorts Setup Wizard.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from core import SUBPROCESS_FLAGS
from core.cancellation import OperationCancelled, check_cancelled
from core.gemini_models import (
    DEFAULT_GEMINI_MODEL,
    GeminiAPIError,
    build_gemini_candidate_models,
    is_gemini_auth_error,
    is_gemini_model_unavailable_error,
    is_gemini_quota_error,
)
from core.logging_utils import DIAG_LOG_PATH, append_diag_log
from core.transcriber import TranscriptResult, WordTimestamp, format_hh_mm_ss

OLLAMA_BASE_URL = "http://localhost:11434"


def normalize_ollama_url(base_url: str | None) -> str:
    """Normalize custom Ollama base URL (strip whitespace/trailing slash, default to localhost:11434)."""
    clean = str(base_url or "").strip().rstrip("/")
    if not clean:
        return OLLAMA_BASE_URL
    if "://" not in clean:
        clean = f"http://{clean}"
    return clean
_REAL_SENT_END_PUNCT = (".", "?", "!", "。", "？", "！")
_SENT_END_PUNCT = _REAL_SENT_END_PUNCT + ("…",)
_DEPENDENT_START_WORDS = {
    "çünkü", "fakat", "ama", "yani", "ancak", "lakin", "dolayısıyla",
    "because", "but", "however", "so", "therefore", "though", "although",
    "aber", "denn", "jedoch", "weil",
    "но", "потому", "однако", "значит",
}


def _is_dependent_start_word(text: str) -> bool:
    cleaned = text.strip().strip(".,!?;:\"'“”‘’()[]…").replace("İ", "i").lower()
    return bool(cleaned) and cleaned in _DEPENDENT_START_WORDS


def _log_shorts_diag(entry: str) -> None:
    """Append a single diagnostic line to logs/klipTakt.log."""
    append_diag_log(entry)


@dataclass
class SelectedShortClip:
    start_str: str
    end_str: str
    start_sec: float
    end_sec: float
    title: str
    description: str
    reason: str

    @property
    def duration_sec(self) -> float:
        return round(self.end_sec - self.start_sec, 2)


def parse_timestamp_to_seconds(ts_str: Any) -> float:
    """Parse float/int seconds, 'HH:MM:SS', 'MM:SS', '85.4s', '85.4 sn', '85sec', etc."""
    if isinstance(ts_str, (int, float)):
        return float(ts_str)
    clean = str(ts_str).strip().replace(",", ".")
    if not clean:
        raise ValueError("Empty timestamp")
    if ":" in clean:
        parts = clean.split(":")
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        raise ValueError(f"Invalid colon timestamp: {ts_str!r}")
    stripped = re.sub(r"\s*(?:seconds?|secs?|sn|s)\s*$", "", clean, flags=re.IGNORECASE).strip()
    return float(stripped)


SYSTEM_INSTRUCTION_MULTILINGUAL = """\
You are an expert vertical short-form video editor and viral content strategist.
You will receive a timestamped transcript of a video (or a 5-minute window of a longer video).

CRITICAL LANGUAGE RULE:
- Whatever spoken language is used in the video transcript, you MUST generate `title`, `description` (with hashtags), and `reason` strictly in that EXACT SAME spoken language! Never translate them into another language.

Selection Rules:
1. Find ONLY genuinely engaging, self-contained segments with a strong opening hook in the first 3 seconds, clear development, and a satisfying payoff.
2. There is NO fixed clip quota: if a window has 0 strong clips, return an empty list; if it has multiple strong non-overlapping clips, return all of them. Never pick filler or cut-off segments.
3. Every selected clip MUST have a duration between 35 and 50 seconds.
4. Every clip MUST start at the beginning of a sentence and end cleanly at the completion of a sentence (never cut mid-sentence).
5. Clips must not overlap with each other.
6. Return timestamps strictly in "HH:MM:SS" format (e.g. "00:04:12").
7. If the video contains a sponsor read or advertisement segment and other strong story/topic segments exist, prefer the main content segments over the sponsor read.
"""


OLLAMA_CLIP_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "string", "description": "HH:MM:SS start timestamp"},
                    "end": {"type": "string", "description": "HH:MM:SS end timestamp"},
                    "title": {"type": "string", "description": "Catchy title in the video's spoken language"},
                    "description": {
                        "type": "string",
                        "description": "Description and hashtags (#shorts) in the video's spoken language",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Why this clip works, written in the video's spoken language",
                    },
                },
                "required": ["start", "end", "title", "description", "reason"],
            },
        }
    },
    "required": ["clips"],
}


def refine_clip_boundaries(
    transcript: TranscriptResult,
    start_sec: float,
    end_sec: float,
) -> tuple[float, float]:
    """Snap HH:MM:SS clip timestamps to exact completed sentence boundaries from Whisper."""
    refined_start = start_sec
    refined_end = end_sec

    for seg in transcript.segments:
        if abs(seg.start - start_sec) <= 0.85:
            refined_start = max(0.0, seg.start - 0.1)
            break

    for seg in reversed(transcript.segments):
        if (seg.start + 0.3 < end_sec <= seg.end) or abs(seg.end - end_sec) <= 0.85:
            refined_end = min(transcript.duration_sec, seg.end)
            break

    if refined_end - refined_start >= 59.2:
        refined_end = refined_start + 59.0

    return round(refined_start, 3), round(refined_end, 3)


def _deduplicate_overlapping_clips(clips: list[SelectedShortClip]) -> list[SelectedShortClip]:
    """Merge/deduplicate overlapping selections coming from 1-minute overlap chunks."""
    if not clips:
        return []
    ordered = sorted(clips, key=lambda c: c.start_sec)
    kept: list[SelectedShortClip] = [ordered[0]]
    for cand in ordered[1:]:
        prev = kept[-1]
        overlap = min(prev.end_sec, cand.end_sec) - max(prev.start_sec, cand.start_sec)
        if overlap > 3.0:
            # Prefer clip closer to ideal 42s target duration
            prev_dist = abs(prev.duration_sec - 42.5)
            cand_dist = abs(cand.duration_sec - 42.5)
            if cand_dist < prev_dist:
                kept[-1] = cand
        else:
            kept.append(cand)
    return kept


def _is_sentence_end_word(text: str) -> bool:
    cleaned = text.strip().rstrip("\"'”’»)]")
    return bool(cleaned) and cleaned.endswith(_SENT_END_PUNCT)


def _is_real_sentence_end_word(text: str) -> bool:
    """Return True only for a real sentence-ending punctuation mark, excluding ellipses."""
    cleaned = text.strip().rstrip("\"'”’»)]")
    if not cleaned:
        return False
    if cleaned.endswith("...") or cleaned.endswith("…"):
        return False
    return cleaned.endswith(_REAL_SENT_END_PUNCT)


def _flatten_transcript_words(transcript: TranscriptResult) -> list[WordTimestamp]:
    words: list[WordTimestamp] = []
    for seg in transcript.segments:
        if seg.words:
            words.extend(seg.words)
        elif seg.text.strip():
            words.append(
                WordTimestamp(
                    word=seg.text.strip(),
                    start=float(seg.start),
                    end=float(seg.end),
                    probability=0.9,
                )
            )
    words.sort(key=lambda w: (w.start, w.end))
    return words


def snap_clip_to_sentence_boundaries(
    clip: SelectedShortClip,
    transcript: TranscriptResult,
    min_dur: float = 25.0,
    max_dur: float = 55.0,
) -> SelectedShortClip:
    """Align clip start/end strictly to clean sentence boundaries without mid-sentence cuts.
    - Start protection: if `start` falls mid-sentence (prev word lacks sentence-end punct and
      gap < 0.45s), search up to 4.0s back for true sentence start (if <= max_dur); otherwise
      search up to 4.5s forward for the next full sentence start (if >= min_dur).
      Adds 0.18s pre-pad without bleeding into the previous sentence's last syllable.
    - End protection: adjusts end into [min_dur, max_dur] on a sentence boundary when possible,
      adds 0.20s post-pad without pulling in the next sentence's first word.
    """
    words = _flatten_transcript_words(transcript)
    if not words:
        return clip

    total_dur = max(float(transcript.duration_sec or 0.0), float(words[-1].end))

    def _is_sent_start(idx: int) -> bool:
        if idx <= 0:
            return True
        if _is_sentence_end_word(words[idx - 1].word):
            return True
        return (words[idx].start - words[idx - 1].end) >= 0.45

    first_idx = next((i for i, w in enumerate(words) if w.end > clip.start_sec), 0)
    last_idx = max(
        first_idx,
        next((i for i in range(len(words) - 1, -1, -1) if words[i].start < clip.end_sec), first_idx),
    )

    # ---- START PROTECTION ----
    if not _is_sent_start(first_idx):
        snapped_start: int | None = None
        # 1) Look back up to 4.0s for the true sentence start
        cur_w_start = words[first_idx].start
        for k in range(first_idx - 1, -1, -1):
            if cur_w_start - words[k].start > 4.0:
                break
            if _is_sent_start(k):
                if (clip.end_sec - words[k].start) <= max_dur:
                    snapped_start = k
                break
        # 2) Otherwise look forward up to 4.5s for the next full sentence start
        if snapped_start is None:
            for k in range(first_idx + 1, len(words)):
                if words[k].start - cur_w_start > 4.5:
                    break
                if _is_sent_start(k):
                    if (clip.end_sec - words[k].start) >= min_dur or total_dur < min_dur:
                        snapped_start = k
                    break
        if snapped_start is not None:
            first_idx = snapped_start

    # Dependent conjunction start protection ("Çünkü", "Fakat", "Ama", "Yani", ...)
    if first_idx > 0 and _is_dependent_start_word(words[first_idx].word):
        cur_w_start = words[first_idx].start
        conj_start: int | None = None
        # 1) Try pulling back up to 4.0s to the previous independent sentence start
        for k in range(first_idx - 1, -1, -1):
            if cur_w_start - words[k].start > 4.0:
                break
            if _is_sent_start(k) and not _is_dependent_start_word(words[k].word):
                if (clip.end_sec - words[k].start) <= max_dur:
                    conj_start = k
                break
        # 2) Otherwise shift forward (up to 8.0s) to the next full independent sentence start
        if conj_start is None:
            for k in range(first_idx + 1, len(words)):
                if words[k].start - cur_w_start > 8.0:
                    break
                if _is_sent_start(k) and not _is_dependent_start_word(words[k].word):
                    if (clip.end_sec - words[k].start) >= min_dur:
                        conj_start = k
                    break
        if conj_start is not None:
            first_idx = conj_start

    pre_pad = 0.18
    new_start = max(0.0, words[first_idx].start - pre_pad)
    if first_idx > 0:
        prev_end = words[first_idx - 1].end
        if new_start < prev_end + 0.03:
            new_start = min(words[first_idx].start, prev_end + 0.03)

    # ---- DURATION CLAMP & END PROTECTION ----
    if last_idx < first_idx:
        last_idx = first_idx

    # If clip is shorter than min_dur, expand forward to the next sentence end within max_dur
    if (words[last_idx].end - new_start) < min_dur:
        expanded: int | None = None
        last_fit = last_idx
        for k in range(last_idx + 1, len(words)):
            cand_dur = words[k].end - new_start
            if cand_dur > max_dur:
                break
            last_fit = k
            if cand_dur >= min_dur and _is_sentence_end_word(words[k].word):
                expanded = k
                break
        last_idx = expanded if expanded is not None else last_fit

    # If clip exceeds max_dur, pull back to the last sentence end within max_dur
    if (words[last_idx].end - new_start) > max_dur:
        pulled_sent: int | None = None
        last_within = first_idx
        for k in range(first_idx, len(words)):
            cand_dur = words[k].end - new_start
            if cand_dur > max_dur:
                break
            last_within = k
            if _is_sentence_end_word(words[k].word):
                pulled_sent = k
        last_idx = pulled_sent if (pulled_sent is not None and (words[pulled_sent].end - new_start) >= min_dur * 0.7) else last_within

    # If ending mid-sentence OR trailing with an ellipsis/incomplete 1-3 word fragment
    # (e.g. "...görmüştük. Şim—" / "...görmüştük. Şim..."), trim back to the last real
    # completed sentence end. Keep scanning until BOTH >3 words AND >4.5s have passed.
    # Only if none exists, try advancing cleanly to the next sentence end.
    if not _is_real_sentence_end_word(words[last_idx].word):
        trimmed_back: int | None = None
        end_w_end = words[last_idx].end
        min_keep_dur = min(min_dur, 20.0)
        for k in range(last_idx - 1, first_idx - 1, -1):
            words_after = last_idx - k
            time_after = end_w_end - words[k].end
            if words_after > 3 and time_after > 4.5:
                break
            if _is_real_sentence_end_word(words[k].word):
                if (words[k].end - new_start) >= min_keep_dur:
                    trimmed_back = k
                break
        if trimmed_back is not None:
            last_idx = trimmed_back
        elif not _is_sentence_end_word(words[last_idx].word):
            for k in range(last_idx + 1, len(words)):
                cand_dur = words[k].end - new_start
                if cand_dur > max_dur:
                    break
                if _is_sentence_end_word(words[k].word):
                    last_idx = k
                    break

    post_pad = 0.18
    new_end = min(total_dur, words[last_idx].end + post_pad)
    if last_idx + 1 < len(words):
        next_start = words[last_idx + 1].start
        new_end = min(new_end, max(words[last_idx].end, next_start - 0.04))

    if new_end - new_start > 59.2:
        new_end = new_start + 59.0

    new_start = round(max(0.0, new_start), 3)
    new_end = round(min(total_dur, max(new_start + 1.0, new_end)), 3)

    return SelectedShortClip(
        start_str=format_hh_mm_ss(new_start),
        end_str=format_hh_mm_ss(new_end),
        start_sec=new_start,
        end_sec=new_end,
        title=clip.title,
        description=clip.description,
        reason=clip.reason,
    )


def _parse_raw_clip_items(
    raw_items: list[dict[str, Any]],
    transcript: TranscriptResult,
    min_duration: int = 35,
    max_duration: int = 50,
    window_start_sec: float | None = None,
    window_end_sec: float | None = None,
    stats: dict[str, int] | None = None,
) -> list[SelectedShortClip]:
    raw_min = 12.0 if transcript.duration_sec < 30.0 else 18.0
    raw_max = 80.0
    parsed: list[SelectedShortClip] = []

    def _bump(key: str) -> None:
        if stats is not None:
            stats[key] = stats.get(key, 0) + 1

    for item in raw_items:
        if not isinstance(item, dict):
            _bump("parse_err")
            continue
        try:
            raw_start = item.get("start") if item.get("start") is not None else item.get("baslangic")
            raw_end = item.get("end") if item.get("end") is not None else item.get("bitis")
            if raw_start is None or raw_end is None:
                _bump("parse_err")
                continue
            s_sec = parse_timestamp_to_seconds(raw_start)
            e_sec = parse_timestamp_to_seconds(raw_end)
        except (ValueError, TypeError):
            _bump("parse_err")
            continue

        # Auto-correct window-relative timestamps produced by local LLMs on offset chunks
        if window_start_sec is not None and window_start_sec >= 60.0:
            win_span = (
                (window_end_sec - window_start_sec)
                if window_end_sec is not None
                else 300.0
            )
            if 0.0 <= s_sec < win_span and 0.0 < e_sec <= win_span + 15.0 and e_sec > s_sec:
                s_sec += window_start_sec
                e_sec += window_start_sec

        s_sec = max(0.0, s_sec)
        e_sec = min(transcript.duration_sec, e_sec)
        if e_sec <= s_sec:
            _bump("dur_rejected")
            continue

        dur = e_sec - s_sec
        if dur < raw_min or dur > raw_max:
            _bump("dur_rejected")
            continue

        title = str(item.get("title") or item.get("baslik") or "Shorts").strip()
        desc = str(item.get("description") or item.get("aciklama") or "#shorts").strip()
        reason = str(item.get("reason") or item.get("neden_secildi") or "").strip()

        raw_clip = SelectedShortClip(
            start_str=format_hh_mm_ss(s_sec),
            end_str=format_hh_mm_ss(e_sec),
            start_sec=round(s_sec, 3),
            end_sec=round(e_sec, 3),
            title=title,
            description=desc,
            reason=reason,
        )
        snapped = snap_clip_to_sentence_boundaries(
            raw_clip,
            transcript,
            min_dur=25.0,
            max_dur=55.0,
        )
        if 22.0 <= snapped.duration_sec <= 59.2:
            parsed.append(snapped)
            _bump("accepted")
        else:
            _bump("snap_rejected")
    return parsed


# ---------------------------------------------------------------------------
# Engine 1: Local AI (Ollama - 5-min chunks with 1-min overlap)
# ---------------------------------------------------------------------------

def select_clips_ollama(
    transcript: TranscriptResult,
    model_name: str = "qwen2.5:7b",
    min_duration: int = 35,
    max_duration: int = 50,
    base_url: str = OLLAMA_BASE_URL,
    progress_callback: Callable[[float], None] | None = None,
    action_energy: dict[str, Any] | None = None,
    action_energy_provider: Callable[[], dict[str, Any] | None] | None = None,
    on_fallback: Callable[[str], None] | None = None,
) -> list[SelectedShortClip]:
    """Analyze transcript in 5-minute (300s) chunks with 1-minute (60s) overlap via Ollama JSON Schema.
    Automatically falls back to select_clips_fast_no_ai on connection/timeout/JSON error or 0 valid clips.
    """
    if not transcript.segments:
        return []

    chunk_len = 300.0
    step_len = 240.0  # 5 min window, 1 min overlap
    total_dur = max(1.0, transcript.duration_sec)

    windows: list[tuple[float, float]] = []
    cursor = 0.0
    while cursor < total_dur:
        w_end = min(total_dur, cursor + chunk_len)
        windows.append((cursor, w_end))
        if w_end >= total_dur:
            break
        cursor += step_len

    all_candidates: list[SelectedShortClip] = []
    raw_count = 0
    reject_stats: dict[str, int] = {
        "parse_err": 0,
        "dur_rejected": 0,
        "snap_rejected": 0,
        "accepted": 0,
    }
    last_reason = "no_valid_clips"
    spoken_lang = transcript.language or "auto"

    for idx, (w_start, w_end) in enumerate(windows):
        check_cancelled("shorts_ai_ollama")
        chunk_text = transcript.format_timestamped_text(start_sec=w_start, end_sec=w_end)
        if len(chunk_text.strip()) < 30:
            if progress_callback is not None:
                progress_callback((idx + 1) / len(windows))
            continue

        user_prompt = (
            f"Detected spoken language code of video: {spoken_lang}\n"
            f"REMINDER: Generate title, description, and reason strictly in the video's spoken language ({spoken_lang})!\n"
            f"Window range: {format_hh_mm_ss(w_start)} - {format_hh_mm_ss(w_end)}\n"
            f"Target clip duration: {min_duration} - {max_duration} seconds.\n\n"
            f"Timestamped transcript:\n{chunk_text}"
        )

        is_last = idx == (len(windows) - 1)
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_INSTRUCTION_MULTILINGUAL},
                {"role": "user", "content": user_prompt},
            ],
            "format": OLLAMA_CLIP_JSON_SCHEMA,
            "stream": False,
            "keep_alive": 0 if is_last else "3m",
            "options": {"temperature": 0.25, "num_ctx": 8192},
        }

        eff_base_url = normalize_ollama_url(base_url)
        req = urllib.request.Request(
            f"{eff_base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                raw_body = resp.read().decode("utf-8")
            check_cancelled("shorts_ai_ollama")
            resp_data = json.loads(raw_body)
        except OperationCancelled:
            raise
        except TimeoutError:
            last_reason = "ollama_timeout"
            continue
        except (urllib.error.URLError, OSError):
            last_reason = "ollama_connection_error"
            break
        except json.JSONDecodeError:
            last_reason = "llm_json_error"
            continue

        content_str = (resp_data.get("message") or {}).get("content") or '{"clips": []}'
        try:
            parsed_json = json.loads(content_str)
            items = parsed_json.get("clips", []) if isinstance(parsed_json, dict) else parsed_json
            if isinstance(items, list):
                raw_count += len(items)
                all_candidates.extend(
                    _parse_raw_clip_items(
                        items,
                        transcript,
                        min_duration,
                        max_duration,
                        window_start_sec=w_start,
                        window_end_sec=w_end,
                        stats=reject_stats,
                    )
                )
        except json.JSONDecodeError:
            last_reason = "llm_json_error"

        if progress_callback is not None:
            progress_callback((idx + 1) / len(windows))

    check_cancelled("shorts_ai_ollama")
    clips = _deduplicate_overlapping_clips(all_candidates)
    if clips:
        _log_shorts_diag(
            f"ai_ok engine=ollama clips={len(clips)} raw_candidates={raw_count} "
            f"parse_err={reject_stats['parse_err']} dur_rej={reject_stats['dur_rejected']} "
            f"snap_rej={reject_stats['snap_rejected']}"
        )
        return clips

    eff_energy = (
        action_energy
        if action_energy is not None
        else (action_energy_provider() if action_energy_provider is not None else None)
    )
    fallback = select_clips_fast_no_ai(
        transcript=transcript,
        action_energy=eff_energy,
        min_duration=min_duration,
        max_duration=max_duration,
        progress_callback=progress_callback,
    )
    _log_shorts_diag(
        f"ai_fallback engine=ollama reason={last_reason} raw_candidates={raw_count} "
        f"parse_err={reject_stats['parse_err']} dur_rej={reject_stats['dur_rejected']} "
        f"snap_rej={reject_stats['snap_rejected']} fallback_clips={len(fallback)}"
    )
    if on_fallback is not None:
        on_fallback(last_reason)
    return fallback


# ---------------------------------------------------------------------------
# Engine 2: Google Gemini API (Optional, with fallback model rotation)
# ---------------------------------------------------------------------------

def select_clips_gemini(
    transcript: TranscriptResult,
    api_key: str,
    model_name: str = DEFAULT_GEMINI_MODEL,
    min_duration: int = 35,
    max_duration: int = 50,
    progress_callback: Callable[[float], None] | None = None,
    action_energy: dict[str, Any] | None = None,
    action_energy_provider: Callable[[], dict[str, Any] | None] | None = None,
    on_fallback: Callable[[str], None] | None = None,
    retry_wait_sec: float = 2.5,
) -> list[SelectedShortClip]:
    """Select strong 35-50s Shorts clips using google-genai with unified fallback model rotation.
    Raises GeminiAPIError immediately on 401/403 auth errors or when all fallback models fail;
    falls back to select_clips_fast_no_ai only when Gemini succeeds with 0 valid clips.
    """
    if not transcript.segments:
        return []

    reject_stats: dict[str, int] = {
        "parse_err": 0,
        "dur_rejected": 0,
        "snap_rejected": 0,
        "accepted": 0,
    }

    def _fallback(reason: str, raw_candidates: int = 0) -> list[SelectedShortClip]:
        eff_energy = (
            action_energy
            if action_energy is not None
            else (action_energy_provider() if action_energy_provider is not None else None)
        )
        fb = select_clips_fast_no_ai(
            transcript=transcript,
            action_energy=eff_energy,
            min_duration=min_duration,
            max_duration=max_duration,
            progress_callback=progress_callback,
        )
        _log_shorts_diag(
            f"ai_fallback engine=gemini reason={reason} raw_candidates={raw_candidates} "
            f"parse_err={reject_stats['parse_err']} dur_rej={reject_stats['dur_rejected']} "
            f"snap_rej={reject_stats['snap_rejected']} fallback_clips={len(fb)}"
        )
        if on_fallback is not None:
            on_fallback(reason)
        return fb

    if not api_key or not api_key.strip():
        _log_shorts_diag("shorts_gemini_missing_key")
        raise GeminiAPIError("missing_key", "Gemini API key is missing.")

    succeeded_model = ""
    saw_quota_error = False
    try:
        from google import genai
        from google.genai import types
        from pydantic import BaseModel, Field

        class GeminiClipSchema(BaseModel):
            start: str = Field(description="Clip start timestamp strictly in HH:MM:SS format")
            end: str = Field(description="Clip end timestamp strictly in HH:MM:SS format")
            title: str = Field(
                description="Engaging Shorts title strictly in the spoken language of the video"
            )
            description: str = Field(
                description="Shorts description and hashtags strictly in the spoken language of the video"
            )
            reason: str = Field(
                description="Short explanation of why this clip is strong, in the spoken language of the video"
            )

        client = genai.Client(
            api_key=api_key.strip(),
            http_options=types.HttpOptions(timeout=90_000),
        )

        spoken_lang = transcript.language or "auto"
        transcript_text = transcript.format_timestamped_text()
        total_dur_str = format_hh_mm_ss(transcript.duration_sec)

        user_prompt = (
            f"Video filename: {transcript.video_name}\n"
            f"Detected spoken language: {spoken_lang}\n"
            f"Total duration: {total_dur_str}\n"
            f"Required clip duration: {min_duration} - {max_duration} seconds.\n"
            "IMPORTANT: Whatever spoken language is used in the video transcript, generate title, "
            "description, and reason strictly in that same spoken language!\n\n"
            f"Timestamped transcript:\n{transcript_text}"
        )

        candidate_models = build_gemini_candidate_models(model_name)

        if progress_callback is not None:
            progress_callback(0.2)

        response = None
        last_err_msg = ""
        for active_model in candidate_models:
            check_cancelled("shorts_ai_gemini")
            for attempt in range(1, 3):
                check_cancelled("shorts_ai_gemini")
                try:
                    response = client.models.generate_content(
                        model=active_model,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=SYSTEM_INSTRUCTION_MULTILINGUAL,
                            response_mime_type="application/json",
                            response_schema=list[GeminiClipSchema],
                            temperature=0.3,
                        ),
                    )
                    check_cancelled("shorts_ai_gemini")
                    succeeded_model = active_model
                    break
                except OperationCancelled:
                    raise
                except Exception as err:
                    code = getattr(err, "code", None)
                    err_lower = str(err).lower()
                    err_summary = f"{type(err).__name__} code={code} {str(err)[:160]}"
                    if is_gemini_auth_error(err):
                        _log_shorts_diag(
                            f"shorts_gemini_auth_err model={active_model} err={err_summary}"
                        )
                        raise GeminiAPIError(
                            "auth",
                            f"Gemini API key rejected ({active_model}): {str(err)[:160]}",
                        ) from err
                    if is_gemini_quota_error(err):
                        saw_quota_error = True
                        last_err_msg = f"Gemini 429 rate limit ({active_model}): {str(err)[:160]}"
                        _log_shorts_diag(
                            f"shorts_gemini_429 model={active_model} attempt={attempt} err={err_summary}"
                        )
                        if attempt < 2 and retry_wait_sec > 0:
                            time.sleep(retry_wait_sec)
                        elif attempt >= 2:
                            break
                    elif code in {500, 502, 503, 504} or "timeout" in err_lower:
                        last_err_msg = err_summary
                        _log_shorts_diag(
                            f"shorts_gemini_transient model={active_model} attempt={attempt} err={err_summary}"
                        )
                        if attempt < 2 and retry_wait_sec > 0:
                            time.sleep(retry_wait_sec)
                        elif attempt >= 2:
                            break
                    elif is_gemini_model_unavailable_error(err):
                        last_err_msg = f"Gemini model unavailable ({active_model}): {str(err)[:160]}"
                        _log_shorts_diag(
                            f"shorts_gemini_model_unavailable model={active_model} err={err_summary}"
                        )
                        break
                    else:
                        last_err_msg = err_summary
                        _log_shorts_diag(
                            f"shorts_gemini_err model={active_model} err={err_summary}"
                        )
                        break
            if response is not None:
                break

        if response is None:
            err_kind = "quota" if saw_quota_error else "models_failed"
            _log_shorts_diag(f"shorts_gemini_all_failed kind={err_kind} err={last_err_msg}")
            raise GeminiAPIError(err_kind, last_err_msg or "All Gemini fallback models failed.")

        if progress_callback is not None:
            progress_callback(0.9)

        raw_list = json.loads((response.text or "[]").strip())
        if not isinstance(raw_list, list):
            return _fallback("llm_json_error")
    except (OperationCancelled, GeminiAPIError):
        raise
    except json.JSONDecodeError:
        return _fallback("llm_json_error")
    except Exception as exc:
        _log_shorts_diag(f"shorts_gemini_error err={exc}")
        raise GeminiAPIError("models_failed", str(exc)) from exc

    clips = _deduplicate_overlapping_clips(
        _parse_raw_clip_items(
            raw_list,
            transcript,
            min_duration,
            max_duration,
            stats=reject_stats,
        )
    )
    if progress_callback is not None:
        progress_callback(1.0)
    if clips:
        _log_shorts_diag(
            f"ai_ok engine=gemini model={succeeded_model} clips={len(clips)} raw_candidates={len(raw_list)} "
            f"parse_err={reject_stats['parse_err']} dur_rej={reject_stats['dur_rejected']} "
            f"snap_rej={reject_stats['snap_rejected']}"
        )
        return clips
    return _fallback("no_valid_clips", raw_candidates=len(raw_list))


# ---------------------------------------------------------------------------
# Engine 3: Fast Mode (No AI - Speech Density + Audio Energy Peaks)
# ---------------------------------------------------------------------------

_FAST_TEMPLATES: dict[str, dict[str, str]] = {
    "tr": {
        "tags": "#shorts #kesit #öneçıkanlar",
        "reason": "Yüksek konuşma yoğunluğu ({wps:.1f} kelime/sn) ve ses enerjisi piki ({peaks} aksiyon sn).",
    },
    "en": {
        "tags": "#shorts #highlights #clips",
        "reason": "High speech density ({wps:.1f} words/s) and audio energy peaks ({peaks} peak secs).",
    },
    "de": {
        "tags": "#shorts #highlights #clips",
        "reason": "Hohe Sprechdichte ({wps:.1f} Wörter/s) und Audio-Energiespitzen ({peaks} Sek.).",
    },
    "ru": {
        "tags": "#shorts #моменты #хайлайты",
        "reason": "Высокая плотность речи ({wps:.1f} сл/с) и пики аудиоэнергии ({peaks} сек.).",
    },
    "zh": {
        "tags": "#shorts #精彩片段 #高能时刻",
        "reason": "高语速密度与音频能量峰值（峰值 {peaks} 秒）。",
    },
}


def _clean_hook_title(text: str, max_len: int = 68) -> str:
    clean = re.sub(r"\s+", " ", text).strip(" ,;:-")
    if not clean:
        return "Shorts Highlight"
    if len(clean) <= max_len:
        return clean
    cut = clean[: max_len - 3].rsplit(" ", 1)[0] if " " in clean[: max_len - 3] else clean[: max_len - 3]
    return cut.rstrip(" ,;:-") + "..."


def select_clips_fast_no_ai(
    transcript: TranscriptResult,
    action_energy: dict[str, Any] | None = None,
    min_duration: int = 35,
    max_duration: int = 50,
    progress_callback: Callable[[float], None] | None = None,
) -> list[SelectedShortClip]:
    """Zero-VRAM / Zero-API clip selector combining speech density + audio energy peaks.
    When speech segments are empty (pure gameplay / muted mic), falls back to sliding
    audio-action-peak windows.
    """
    segs = transcript.segments

    per_sec_map: dict[int, dict[str, Any]] = {}
    if action_energy and "saniye_bazli" in action_energy:
        for item in action_energy["saniye_bazli"]:
            per_sec_map[int(item["saniye"])] = item

    lang_key = (transcript.language or "en").lower()[:2]
    tpl = _FAST_TEMPLATES.get(lang_key, _FAST_TEMPLATES["en"])
    is_cjk = lang_key in {"zh", "ja", "ko"}

    candidates: list[tuple[float, SelectedShortClip]] = []

    if not segs:
        if not per_sec_map:
            return []
        total_dur = max(transcript.duration_sec, float(max(per_sec_map.keys()) + 1))
        win_dur = min(float(max_duration), max(float(min_duration), 42.0))
        if total_dur < 12.0:
            return []
        if total_dur < win_dur:
            win_dur = total_dur
        step_sec = 10.0
        peak_candidates: list[tuple[float, SelectedShortClip]] = []
        energy_only_candidates: list[tuple[float, SelectedShortClip]] = []
        max_start = max(0.0, total_dur - win_dur)
        cursor = 0.0
        tag_prefix = tpl["tags"].split()[0] if tpl.get("tags") else "#shorts"
        while cursor <= max_start + 0.01:
            check_cancelled("shorts_ai_fast")
            w_start = round(min(cursor, max_start), 3)
            w_end = round(min(total_dur, w_start + win_dur), 3)
            sec_lo = int(w_start)
            sec_hi = int(w_end) + 1
            peak_secs = 0
            energy_vals: list[float] = []
            for sec in range(sec_lo, sec_hi):
                info = per_sec_map.get(sec)
                if info:
                    if info.get("aksiyon_piki"):
                        peak_secs += 1
                    p_db = float(info.get("peak_100ms_dbfs", -70.0))
                    energy_vals.append(min(1.0, max(0.0, (p_db + 70.0) / 60.0)))
            avg_energy = (sum(energy_vals) / len(energy_vals)) if energy_vals else 0.0
            peak_ratio = min(1.0, peak_secs / max(5.0, (w_end - w_start) * 0.30))
            score = 0.55 * peak_ratio + 0.45 * avg_energy
            ts_label = format_hh_mm_ss(w_start)
            clip_obj = SelectedShortClip(
                start_str=ts_label,
                end_str=format_hh_mm_ss(w_end),
                start_sec=w_start,
                end_sec=w_end,
                title=f"Highlight {ts_label}",
                description=f"{tag_prefix} — {ts_label}\n\n{tpl['tags']}",
                reason=tpl["reason"].format(wps=0.0, peaks=peak_secs),
            )
            if peak_secs >= 1:
                peak_candidates.append((score, clip_obj))
            energy_only_candidates.append((score, clip_obj))
            if max_start <= 0.0:
                break
            cursor += step_sec
        candidates = peak_candidates if peak_candidates else energy_only_candidates
        candidates.sort(key=lambda item: item[0], reverse=True)
        max_clips = max(1, min(10, int(total_dur // 240) + 1))
        min_spacing = 15.0
        selected_fallback: list[SelectedShortClip] = []
        top_score = candidates[0][0] if candidates else 0.0
        for score, clip in candidates:
            if len(selected_fallback) >= max_clips:
                break
            if selected_fallback and score < top_score * 0.68:
                break
            overlaps = any(
                not (
                    clip.end_sec + min_spacing <= ex.start_sec
                    or clip.start_sec >= ex.end_sec + min_spacing
                )
                for ex in selected_fallback
            )
            if not overlaps:
                selected_fallback.append(clip)
        selected_fallback.sort(key=lambda c: c.start_sec)
        if progress_callback is not None:
            progress_callback(1.0)
        return selected_fallback

    n = len(segs)

    def _scan_speech_windows(win_min: int, win_max: int) -> list[tuple[float, SelectedShortClip]]:
        found: list[tuple[float, SelectedShortClip]] = []
        for i in range(n):
            if i % 16 == 0:
                check_cancelled("shorts_ai_fast")
            s_start = segs[i].start
            for j in range(i, n):
                s_end = segs[j].end
                dur = s_end - s_start
                if dur < win_min:
                    continue
                if dur > win_max:
                    break

                window_segs = segs[i : j + 1]
                joined_text = " ".join(s.text for s in window_segs)
                if is_cjk:
                    token_count = len(re.sub(r"\s+", "", joined_text))
                else:
                    token_count = sum(max(1, len(s.words)) for s in window_segs)

                wps = token_count / max(1.0, dur)
                spoken_dur = sum(max(0.1, s.end - s.start) for s in window_segs)
                speech_coverage = min(1.0, spoken_dur / max(1.0, dur))

                sec_lo = int(s_start)
                sec_hi = int(s_end) + 1
                peak_secs = 0
                energy_vals: list[float] = []
                for sec in range(sec_lo, sec_hi):
                    info = per_sec_map.get(sec)
                    if info:
                        if info.get("aksiyon_piki"):
                            peak_secs += 1
                        p_db = float(info.get("peak_100ms_dbfs", -70.0))
                        energy_vals.append(min(1.0, max(0.0, (p_db + 70.0) / 60.0)))

                avg_energy = (sum(energy_vals) / len(energy_vals)) if energy_vals else 0.35
                peak_ratio = min(1.0, peak_secs / max(5.0, dur * 0.30))
                punct_bonus = 0.08 if any(ch in segs[i].text for ch in ("!", "?", "！", "？")) else 0.0
                sentence_end_bonus = (
                    0.08 if segs[j].text.endswith((".", "!", "?", "。", "！", "？")) else 0.0
                )

                norm_rate = min(1.0, wps / (4.2 if is_cjk else 2.8))
                score = (
                    0.35 * speech_coverage
                    + 0.25 * norm_rate
                    + 0.22 * avg_energy
                    + 0.18 * peak_ratio
                    + punct_bonus
                    + sentence_end_bonus
                )

                hook_title = _clean_hook_title(segs[i].text)
                summary_body = _clean_hook_title(
                    " ".join(s.text for s in window_segs[:2]), max_len=140
                )
                desc = f"{summary_body}\n\n{tpl['tags']}"
                reason = tpl["reason"].format(wps=wps, peaks=peak_secs)

                found.append(
                    (
                        score,
                        SelectedShortClip(
                            start_str=format_hh_mm_ss(s_start),
                            end_str=format_hh_mm_ss(s_end),
                            start_sec=round(s_start, 3),
                            end_sec=round(s_end, 3),
                            title=hook_title,
                            description=desc,
                            reason=reason,
                        ),
                    )
                )
        return found

    candidates = _scan_speech_windows(min_duration, max_duration)
    # Relaxed second pass (25-58s) if strict 35-50s produced 0 candidates
    if not candidates:
        candidates = _scan_speech_windows(25, 58)

    # Fallback if segments didn't span 25..58s cleanly (e.g., short test clip >= 15s)
    if not candidates and transcript.duration_sec >= 15.0:
        s_start = segs[0].start
        s_end = min(transcript.duration_sec, s_start + min(max_duration, transcript.duration_sec))
        if s_end - s_start >= 12.0:
            hook_title = _clean_hook_title(segs[0].text)
            candidates.append(
                (
                    0.5,
                    SelectedShortClip(
                        start_str=format_hh_mm_ss(s_start),
                        end_str=format_hh_mm_ss(s_end),
                        start_sec=round(s_start, 3),
                        end_sec=round(s_end, 3),
                        title=hook_title,
                        description=f"{hook_title}\n\n{tpl['tags']}",
                        reason=tpl["reason"].format(wps=1.5, peaks=0),
                    ),
                )
            )

    candidates.sort(key=lambda item: item[0], reverse=True)
    max_clips = max(1, min(10, int(transcript.duration_sec // 240) + 1))
    min_spacing = 15.0

    selected: list[SelectedShortClip] = []
    top_score = candidates[0][0] if candidates else 0.0

    for score, clip in candidates:
        if len(selected) >= max_clips:
            break
        if selected and score < top_score * 0.68:
            break
        overlaps = any(
            not (clip.end_sec + min_spacing <= ex.start_sec or clip.start_sec >= ex.end_sec + min_spacing)
            for ex in selected
        )
        if not overlaps:
            selected.append(
                snap_clip_to_sentence_boundaries(clip, transcript, min_dur=25.0, max_dur=55.0)
            )

    selected = _deduplicate_overlapping_clips(selected)
    if progress_callback is not None:
        progress_callback(1.0)
    return selected


# ---------------------------------------------------------------------------
# Hardware GPU/VRAM Detection & Ollama Helper Utilities for Shorts Wizard
# ---------------------------------------------------------------------------

def detect_gpu_and_recommend() -> dict[str, Any]:
    """Read nvidia-smi in background and recommend optimal Shorts engine + Ollama model tier."""
    gpu_name: str | None = None
    vram_mb = 0

    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi and os.name == "nt":
        sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        cand = sys_root / "System32" / "nvidia-smi.exe"
        if cand.is_file():
            nvidia_smi = str(cand)

    if nvidia_smi:
        try:
            res = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=4,
                creationflags=SUBPROCESS_FLAGS,
            )
            if res.returncode == 0 and res.stdout.strip():
                first_line = res.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first_line.split(",")]
                if len(parts) >= 2:
                    gpu_name = parts[0]
                    vram_mb = int(float(parts[1]))
        except Exception:
            pass

    vram_gb = round(vram_mb / 1024.0, 1) if vram_mb > 0 else 0.0

    if not gpu_name or vram_mb < 3200:
        return {
            "has_nvidia": False,
            "gpu_name": gpu_name,
            "vram_mb": vram_mb,
            "vram_gb": vram_gb,
            "tier": "no_gpu",
            "recommended_engine": "fast",
            "recommended_models": [],
            "primary_model": "qwen2.5:3b",
        }
    if vram_mb < 5400:  # 4 GB VRAM
        return {
            "has_nvidia": True,
            "gpu_name": gpu_name,
            "vram_mb": vram_mb,
            "vram_gb": vram_gb,
            "tier": "4gb",
            "recommended_engine": "ollama",
            "recommended_models": ["qwen2.5:3b"],
            "primary_model": "qwen2.5:3b",
        }
    if vram_mb < 7400:  # 6 GB VRAM
        return {
            "has_nvidia": True,
            "gpu_name": gpu_name,
            "vram_mb": vram_mb,
            "vram_gb": vram_gb,
            "tier": "6gb",
            "recommended_engine": "ollama",
            "recommended_models": ["gemma3:4b", "qwen2.5:7b"],
            "primary_model": "gemma3:4b",
        }
    if vram_mb < 11200:  # 8 GB VRAM
        return {
            "has_nvidia": True,
            "gpu_name": gpu_name,
            "vram_mb": vram_mb,
            "vram_gb": vram_gb,
            "tier": "8gb",
            "recommended_engine": "ollama",
            "recommended_models": ["qwen2.5:7b"],
            "primary_model": "qwen2.5:7b",
        }
    # 12 GB+ VRAM
    return {
        "has_nvidia": True,
        "gpu_name": gpu_name,
        "vram_mb": vram_mb,
        "vram_gb": vram_gb,
        "tier": "12gb_plus",
        "recommended_engine": "ollama",
        "recommended_models": ["gemma3:12b", "qwen2.5:14b"],
        "primary_model": "gemma3:12b",
    }


def find_ollama_binary() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    if os.name == "nt":
        candidates: list[Path] = []
        local_app = os.environ.get("LOCALAPPDATA")
        local_base = Path(local_app) if local_app else (Path.home() / "AppData" / "Local")
        candidates.append(local_base / "Programs" / "Ollama" / "ollama.exe")
        prog_files = os.environ.get("ProgramFiles")
        if prog_files:
            candidates.append(Path(prog_files) / "Ollama" / "ollama.exe")
        for cand in candidates:
            if cand.is_file():
                return str(cand)
    return None


def check_ollama_status(base_url: str = OLLAMA_BASE_URL) -> dict[str, Any]:
    """Check if Ollama CLI is installed, if server is running, and list installed local models."""
    import socket
    from urllib.parse import urlparse

    binary = find_ollama_binary()
    installed_models: list[str] = []
    server_running = False

    eff_url = normalize_ollama_url(base_url)
    parsed = urlparse(eff_url)
    raw_host = parsed.hostname or "127.0.0.1"
    tcp_host = "127.0.0.1" if raw_host.lower() == "localhost" else raw_host
    tcp_port = parsed.port or (443 if parsed.scheme == "https" else 80)

    try:
        # Fast TCP check avoids multi-second IPv6+IPv4 localhost timeout on Windows
        with socket.create_connection((tcp_host, tcp_port), timeout=0.35):
            pass
        api_root = eff_url.replace("://localhost", "://127.0.0.1").rstrip("/")
        req = urllib.request.Request(f"{api_root}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            server_running = True
            for m in data.get("models", []):
                name = m.get("name")
                if name:
                    installed_models.append(str(name))
    except Exception:
        server_running = False

    return {
        "installed": binary is not None or server_running,
        "binary": binary,
        "server_running": server_running,
        "models": installed_models,
    }


def pull_ollama_model(
    model_name: str,
    progress_callback: Callable[[str], None] | None = None,
) -> None:
    """Download an Ollama model via 'ollama pull <model>' streaming status lines."""
    binary = find_ollama_binary()
    if not binary:
        raise EnvironmentError("Ollama executable not found.")

    proc = subprocess.Popen(
        [binary, "pull", model_name],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=SUBPROCESS_FLAGS,
    )
    assert proc.stdout is not None
    last_lines: list[str] = []
    for raw_line in proc.stdout:
        clean = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", raw_line).strip()
        if clean:
            last_lines.append(clean)
            if len(last_lines) > 10:
                last_lines.pop(0)
            if progress_callback is not None:
                progress_callback(clean)

    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ollama pull {model_name} failed:\n" + "\n".join(last_lines))
