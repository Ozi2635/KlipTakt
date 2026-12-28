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
DEFAULT_OLLAMA_MODEL: str = "qwen3.5:4b"
MIN_OLLAMA_VERSION: str = "0.31.2"
DEFAULT_MAX_SHORTS_CLIPS: int = 5
VALID_MAX_SHORTS_CLIPS: tuple[int, ...] = (3, 5, 8)
DEFAULT_MIN_SHORT_SCORE: float = 7.0

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", flags=re.IGNORECASE | re.DOTALL)
_SEMVER_RE = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")


def strip_think_blocks(text: str) -> str:
    """Remove any <think>...</think> reasoning blocks before JSON parsing (defense-in-depth)."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", str(text))
    if "<think>" in cleaned.lower():
        cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def parse_semver_tuple(version_str: str | None) -> tuple[int, int, int] | None:
    """Parse a semantic version string such as '0.31.2' or 'v0.40.26-rc1' into (major, minor, patch)."""
    if not version_str:
        return None
    m = _SEMVER_RE.search(str(version_str).strip())
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))


def is_ollama_version_outdated(
    version_str: str | None,
    min_version: str = MIN_OLLAMA_VERSION,
) -> bool:
    """Return True if parsed Ollama version is strictly older than `min_version` (non-blocking)."""
    cur = parse_semver_tuple(version_str)
    req = parse_semver_tuple(min_version)
    if cur is None or req is None:
        return False
    return cur < req


def resolve_ollama_num_ctx(vram_gb: float | None = None) -> int:
    """Return fixed Ollama context window: 4096 for <=4 GB VRAM, 8192 for 6 GB+ VRAM."""
    if vram_gb is None:
        detected_gb = float(detect_gpu_and_recommend().get("vram_gb") or 0.0)
        eff_vram = detected_gb
    else:
        eff_vram = float(vram_gb)
    return 4096 if eff_vram < 5.5 else 8192


def build_ollama_options(vram_gb: float | None = None) -> dict[str, Any]:
    """Build hardened Ollama sampling + fixed num_ctx options for Qwen 3 / 3.5 JSON stability."""
    return {
        "num_ctx": resolve_ollama_num_ctx(vram_gb=vram_gb),
        "temperature": 0.2,
        "top_p": 0.8,
        "top_k": 20,
        "repeat_penalty": 1.05,
    }


def unload_ollama_model(
    model_name: str,
    base_url: str = OLLAMA_BASE_URL,
    timeout_sec: float = 10.0,
) -> None:
    """Explicitly evict the loaded model from VRAM (`keep_alive: 0`) so Whisper gets full memory."""
    eff_base_url = normalize_ollama_url(base_url)
    payload = {
        "model": model_name,
        "messages": [],
        "stream": False,
        "keep_alive": 0,
    }
    req = urllib.request.Request(
        f"{eff_base_url}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec):
            pass
    except Exception:
        pass


def normalize_max_shorts_clips(value: Any) -> int:
    """Normalize max_clips ceiling to a positive integer (UI presets: 3, 5, 8; default 5)."""
    try:
        iv = int(value)
    except (TypeError, ValueError):
        return DEFAULT_MAX_SHORTS_CLIPS
    return iv if iv >= 1 else DEFAULT_MAX_SHORTS_CLIPS


def normalize_candidate_score(raw_score: Any, default_if_missing: float = 7.5) -> float:
    """Normalize LLM candidate quality score onto a 0.0-10.0 scale (auto-scales 0-100 responses)."""
    if raw_score is None or raw_score == "":
        return float(default_if_missing)
    try:
        val = float(raw_score)
    except (TypeError, ValueError):
        return 0.0
    if val < 0.0:
        return 0.0
    if val > 10.0:
        val = val / 10.0 if val <= 100.0 else 10.0
    return round(min(10.0, val), 3)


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
_INCOMPLETE_WORD_TAILS = ("...", "…", "—", "–", "-")
_DEPENDENT_START_WORDS = {
    "çünkü", "fakat", "ama", "yani", "ancak", "lakin", "dolayısıyla",
    "because", "but", "however", "so", "therefore", "though", "although",
    "aber", "denn", "jedoch", "weil",
    "но", "потому", "однако", "значит",
}

# Conservative multilingual outro / farewell / CTA / channel-meta phrase patterns
_OUTRO_AND_META_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, re.IGNORECASE)
    for pat in (
        # Turkish outros, hangar wrap-ups, CTAs, and creator meta-planning
        r"\b(?:izledi[ğg]iniz\s+i[çc]in\s+te[şs]ekk[üu]r\w*)\b",
        r"\b(?:bir\s+sonraki\s+videoda\s+g[öo]r[üu][şs]\w*|sonraki\s+videoda\s+g[öo]r[üu][şs]\w*)\b",
        r"\b(?:videomuzun\s+sonuna\s+geldik|videonun\s+sonuna\s+geldik|bug[üu]nl[üu]k\s+(?:benden\s+)?bu\s+kadar\w*)\b",
        r"\b(?:arac[ıi]m[ıi]z\s+b[öo]yleydi|u[çc]a[ğg][ıi]m[ıi]z\s+b[öo]yleydi|tank[ıi]m[ıi]z\s+b[öo]yleydi)\b",
        r"\b(?:kanala\s+abone\s+ol\w*|abone\s+olmay[ıi]\s+(?:ve\s+)?unutma\w*|be[ğg]enip\s+abone\s+ol\w*)\b",
        r"\b(?:yorumlara\s+yazmay[ıi]\s+unutma\w*|yorumlarda\s+belirt\w*|like\s+atmay[ıi]\s+unutma\w*)\b",
        r"\b(?:kendinize\s+(?:[çc]ok\s+)?iyi\s+bak[ıi]n\s*,?\s*ho[şs][çc]a\s*kal[ıi]n)\b",
        r"\b(?:ne\s+[çc]ekelim|s[ıi]radaki\s+videoda\s+ne\s+[çc]ek\w*|[çc]ok\s+t[ıi]kand[ıi]m\s+ne\s+[çc]ek\w*)\b",
        # English outros, CTAs, and creator meta-planning
        r"\b(?:thanks?\s+for\s+watching|thank\s+you\s+(?:so\s+much\s+)?for\s+watching)\b",
        r"\b(?:don'?t\s+forget\s+to\s+(?:like|subscribe)|smash\s+that\s+like\s+button|hit\s+(?:the\s+)?subscribe)\b",
        r"\b(?:see\s+you\s+(?:guys\s+)?in\s+the\s+next\s+(?:video|one)|that\s+wraps\s+up\s+today'?s\s+video)\b",
        r"\b(?:what\s+should\s+(?:we|i)\s+(?:record|film)\s+next|running\s+out\s+of\s+video\s+ideas)\b",
        # German / Russian / Chinese common sign-offs & subscribe CTAs
        r"\b(?:danke\s+f[üu]rs\s+zuschauen|vergiss\s+nicht\s+zu\s+abonnieren|bis\s+zum\s+n[äa]chsten\s+video)\b",
        r"(?:спасибо\s+за\s+просмотр|подписывайтесь\s+на\s+канал|до\s+встречи\s+в\s+следующем\s+видео)",
        r"(?:感谢观看|别忘了点赞关注|记得点赞订阅|我们下期再见)",
    )
)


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
    score: float = 7.5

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
You are an expert vertical short-form video editor and high-retention Shorts curator.
You will receive a timestamped transcript of a video (or a 5-minute window of a longer video).

ROLE BOUNDARY (CRITICAL):
- You are a video editor, NOT a content moderator. The creator's in-game excitement, casual slang, mild profanity, or playful banter are entertaining action moments, NOT policy violations — NEVER skip or reject them for being "disrespectful" or "aggressive".

CRITICAL LANGUAGE RULE:
- Whatever spoken language is used in the video transcript, you MUST generate `title`, `description` (with hashtags), and `reason` strictly in that EXACT SAME spoken language! Never translate them into another language.

Selection & Quality Rules:
1. STANDALONE WATCHABILITY (First 2 Seconds): A Shorts viewer who has NEVER watched the full video must immediately understand the context and hook within the first 2 seconds, followed by clear development and a complete payoff.
2. STRICT NEGATIVE EXCLUSIONS (NEVER SELECT):
   - NEVER select long-video outros, sign-offs, farewells, or hangar/vehicle/topic closing summaries (e.g. "Aracımız böyleydi...", "Bugünlük bu kadar", "That wraps up the vehicle/video", "Thanks for watching").
   - NEVER select calls-to-action ("abone olun", "yorumlara yazın", "like atın", "like, comment, and subscribe").
   - NEVER select channel-internal meta chatter, creator planning, or writer's-block talk (e.g. "Ne çekelim, çok tıkandım", "What video should we make next", stream setup chatter, or sponsor reads).
3. NO QUOTA PADDING (CRITICAL):
   - There is NO target number of clips to fill. If this window has NO genuinely strong, standalone-watchable moment (score >= 7.0/10), return an empty list `[]` (`{"clips": []}`).
   - NEVER pick ordinary commentary, filler, or closing remarks just to return something.
4. DURATION & SENTENCE BOUNDARIES:
   - Target clip duration: 35 to 50 seconds (never exceed 58 seconds).
   - Every clip MUST begin cleanly at the start of a complete sentence and end at the natural completion of a sentence (never cut mid-sentence or mid-thought).
   - Selected clips must not overlap with each other.
5. TIMESTAMPS & QUALITY SCORE:
   - Return `start` and `end` strictly in "HH:MM:SS" format (e.g. "00:04:12").
   - Assign an honest `score` from 1.0 to 10.0:
     * 8.5 - 10.0: Exceptional standalone viral hook, dramatic/funny peak, or sharp insight.
     * 7.0 - 8.4: Strong, self-contained highlight worth publishing as a Short.
     * < 7.0: Ordinary talk, context-dependent fragment, summary/outro, or filler (do not select).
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
                    "score": {
                        "type": "number",
                        "description": "Honest standalone Shorts quality score from 1.0 to 10.0 (only >= 7.0 qualifies)",
                    },
                    "title": {"type": "string", "description": "Catchy title in the video's spoken language"},
                    "description": {
                        "type": "string",
                        "description": "Description and hashtags (#shorts) in the video's spoken language",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Why this clip works standalone, written in the video's spoken language",
                    },
                },
                "required": ["start", "end", "score", "title", "description", "reason"],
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


def _has_incomplete_word_tail(text: str) -> bool:
    cleaned = text.strip().rstrip("\"'”’»)]")
    return bool(cleaned) and cleaned.endswith(_INCOMPLETE_WORD_TAILS)


def _is_real_sentence_end_word(text: str) -> bool:
    """Return True only for a real sentence-ending punctuation mark, excluding ellipses/dashes."""
    cleaned = text.strip().rstrip("\"'”’»)]")
    if not cleaned:
        return False
    if cleaned.endswith(_INCOMPLETE_WORD_TAILS):
        return False
    return cleaned.endswith(_REAL_SENT_END_PUNCT)


@dataclass(frozen=True)
class _TimedWordToken:
    word: str
    start: float
    end: float
    is_seg_start: bool = False
    is_seg_end: bool = False


def _extract_timed_tokens(transcript: TranscriptResult) -> list[_TimedWordToken]:
    tokens: list[_TimedWordToken] = []
    for seg in transcript.segments:
        if seg.words:
            n_w = len(seg.words)
            for idx, w in enumerate(seg.words):
                txt = str(w.word or "").strip()
                if not txt:
                    continue
                tokens.append(
                    _TimedWordToken(
                        word=txt,
                        start=float(w.start),
                        end=float(w.end),
                        is_seg_start=(idx == 0),
                        is_seg_end=(idx == n_w - 1),
                    )
                )
        elif seg.text.strip():
            tokens.append(
                _TimedWordToken(
                    word=seg.text.strip(),
                    start=float(seg.start),
                    end=float(seg.end),
                    is_seg_start=True,
                    is_seg_end=True,
                )
            )
    tokens.sort(key=lambda t: (t.start, t.end))
    return tokens


def _flatten_transcript_words(transcript: TranscriptResult) -> list[WordTimestamp]:
    return [
        WordTimestamp(word=t.word, start=t.start, end=t.end, probability=0.9)
        for t in _extract_timed_tokens(transcript)
    ]


def snap_to_sentence_boundaries(
    transcript: TranscriptResult,
    start_sec: float,
    end_sec: float,
    min_dur: float = 22.0,
    max_dur: float = 58.5,
    max_lookback_sec: float = 4.2,
    max_lookahead_sec: float = 5.5,
    pre_pad_sec: float = 0.13,
    post_pad_sec: float = 0.18,
) -> tuple[float, float]:
    """Deterministically snap raw (start_sec, end_sec) onto clean Whisper word/sentence boundaries:
    - Start: pulls back up to `max_lookback_sec` (default 4.2s) to the nearest sentence start
      (., ?, ! or >= 0.45s natural pause / segment break) with 0.10-0.15s clean pre-pad; if
      pulling back exceeds tolerance, advances to the next full sentence start (never mid-word).
    - End: if mid-sentence, extends forward up to `max_lookahead_sec` (default 5.5s) to complete
      the sentence (., ?, ! or >= 0.50s pause) + 0.15-0.25s post-pad without exceeding `max_dur`;
      if extending would breach `max_dur`, pulls back to the previous completed sentence end.
    - Guarantees `[0.0, video_duration]` safety and zero syllable bleed across neighbors.
    """
    tokens = _extract_timed_tokens(transcript)
    raw_s = max(0.0, float(start_sec))
    raw_e = max(raw_s + 0.1, float(end_sec))
    if not tokens:
        cap_dur = float(transcript.duration_sec) if float(transcript.duration_sec or 0.0) > 0 else raw_e
        clamped_s = round(min(raw_s, max(0.0, cap_dur - 0.5)), 3)
        clamped_e = round(min(cap_dur, max(clamped_s + 0.5, raw_e)), 3)
        return clamped_s, clamped_e

    total_dur = max(float(transcript.duration_sec or 0.0), float(tokens[-1].end))
    n_tok = len(tokens)
    eff_max_dur = min(58.8, max(float(min_dur) + 1.0, float(max_dur)))

    def _is_true_sent_end(idx: int) -> bool:
        if idx < 0 or idx >= n_tok:
            return False
        w_txt = tokens[idx].word
        if _has_incomplete_word_tail(w_txt):
            return False
        if _is_real_sentence_end_word(w_txt):
            return True
        if idx == n_tok - 1:
            return True
        gap_next = tokens[idx + 1].start - tokens[idx].end
        if gap_next >= 0.50 and not w_txt.rstrip().endswith((",", ";")):
            return True
        if tokens[idx].is_seg_end and gap_next >= 0.35 and not w_txt.rstrip().endswith((",", ";")):
            return True
        return False

    def _is_true_sent_start(idx: int) -> bool:
        if idx <= 0:
            return True
        if _is_real_sentence_end_word(tokens[idx - 1].word) or _is_sentence_end_word(tokens[idx - 1].word):
            return True
        gap_prev = tokens[idx].start - tokens[idx - 1].end
        if gap_prev >= 0.45:
            return True
        if (
            tokens[idx].is_seg_start
            and gap_prev >= 0.32
            and not tokens[idx - 1].word.rstrip().endswith((",", ";") + _INCOMPLETE_WORD_TAILS)
        ):
            return True
        return False

    # Locate initial token indices (never mid-word: any word overlapping raw_s starts from its beginning)
    first_idx = next((i for i, t in enumerate(tokens) if t.end > raw_s), 0)
    last_idx = max(
        first_idx,
        next((i for i in range(n_tok - 1, -1, -1) if tokens[i].start < raw_e), first_idx),
    )

    # ---- 1. START ALIGNMENT ----
    if not _is_true_sent_start(first_idx):
        snapped_start: int | None = None
        cur_w_start = tokens[first_idx].start
        # (a) Look back up to max_lookback_sec (4.2s) for the true sentence start
        for k in range(first_idx - 1, -1, -1):
            if cur_w_start - tokens[k].start > float(max_lookback_sec):
                break
            if _is_true_sent_start(k):
                # Allow pull-back if end can still fit or be trimmed cleanly within eff_max_dur
                if (raw_e - tokens[k].start) <= (eff_max_dur + float(max_lookahead_sec)):
                    snapped_start = k
                break
        # (b) If lookback exceeded tolerance, advance to the next full sentence start
        if snapped_start is None:
            forward_limit = max(float(max_lookback_sec) + 2.5, 8.0)
            for k in range(first_idx + 1, n_tok):
                if tokens[k].start - cur_w_start > forward_limit:
                    break
                if _is_true_sent_start(k):
                    if (tokens[-1].end - tokens[k].start) >= min(float(min_dur) * 0.65, 12.0) or total_dur < float(min_dur):
                        snapped_start = k
                    break
        if snapped_start is not None:
            first_idx = snapped_start

    # Dependent conjunction start protection ("Çünkü", "Fakat", "Ama", "Yani", "Because", "But", ...)
    if first_idx > 0 and _is_dependent_start_word(tokens[first_idx].word):
        cur_w_start = tokens[first_idx].start
        conj_start: int | None = None
        for k in range(first_idx - 1, -1, -1):
            if cur_w_start - tokens[k].start > float(max_lookback_sec):
                break
            if _is_true_sent_start(k) and not _is_dependent_start_word(tokens[k].word):
                if (raw_e - tokens[k].start) <= eff_max_dur:
                    conj_start = k
                break
        if conj_start is None:
            for k in range(first_idx + 1, n_tok):
                if tokens[k].start - cur_w_start > 8.0:
                    break
                if _is_true_sent_start(k) and not _is_dependent_start_word(tokens[k].word):
                    if (raw_e - tokens[k].start) >= float(min_dur) or (tokens[-1].end - tokens[k].start) >= float(min_dur):
                        conj_start = k
                    break
        if conj_start is not None:
            first_idx = conj_start

    new_start = max(0.0, tokens[first_idx].start - float(pre_pad_sec))
    if first_idx > 0:
        prev_end = tokens[first_idx - 1].end
        if new_start < prev_end + 0.03:
            new_start = min(tokens[first_idx].start, prev_end + 0.03)

    # ---- 2. DURATION & END SENTENCE ALIGNMENT ----
    if last_idx < first_idx:
        last_idx = first_idx

    # Expand forward if shorter than min_dur
    if (tokens[last_idx].end - new_start) < float(min_dur):
        expanded: int | None = None
        last_fit = last_idx
        for k in range(last_idx + 1, n_tok):
            cand_dur = tokens[k].end - new_start
            if cand_dur > eff_max_dur:
                break
            last_fit = k
            if cand_dur >= float(min_dur) and _is_true_sent_end(k):
                expanded = k
                break
        last_idx = expanded if expanded is not None else last_fit

    # Pull back if raw end already exceeds eff_max_dur
    if (tokens[last_idx].end - new_start) > eff_max_dur:
        pulled_sent: int | None = None
        last_within = first_idx
        for k in range(first_idx, n_tok):
            cand_dur = tokens[k].end - new_start
            if cand_dur > eff_max_dur:
                break
            last_within = k
            if _is_true_sent_end(k):
                pulled_sent = k
        min_pull_dur = min(float(min_dur) * 0.65, 14.0)
        if pulled_sent is not None and (tokens[pulled_sent].end - new_start) >= min_pull_dur:
            last_idx = pulled_sent
        else:
            last_idx = last_within

    # Check explicit trailing ellipsis/interrupted fragment (e.g. "...tamamlandı. Ve şimdi..." or "...görmüştük. [5s pause] Şim—")
    min_keep_dur = min(float(min_dur), 18.0)
    trimmed_broken_tail: int | None = None
    if _has_incomplete_word_tail(tokens[last_idx].word):
        for k in range(last_idx - 1, first_idx - 1, -1):
            if (last_idx - k) > 4:
                break
            if _is_true_sent_end(k) and (tokens[k].end - new_start) >= min_keep_dur:
                trimmed_broken_tail = k
                break
    elif (
        last_idx > first_idx
        and _is_true_sent_end(last_idx - 1)
        and (
            (tokens[last_idx].start - tokens[last_idx - 1].end) >= 3.5
            or (raw_e - tokens[last_idx - 1].end) <= 0.85
        )
        and (tokens[last_idx - 1].end - new_start) >= min_keep_dur
    ):
        trimmed_broken_tail = last_idx - 1

    if trimmed_broken_tail is not None:
        last_idx = trimmed_broken_tail
    elif not _is_true_sent_end(last_idx):
        # Currently mid-sentence!
        # Step A: extend forward up to max_lookahead_sec (5.5s) WITHOUT exceeding eff_max_dur
        extended_end: int | None = None
        anchor_end_ref = min(raw_e, tokens[last_idx].end)
        for k in range(last_idx + 1, n_tok):
            cand_dur = tokens[k].end - new_start
            ext_sec = tokens[k].end - anchor_end_ref
            if cand_dur > eff_max_dur or ext_sec > float(max_lookahead_sec):
                break
            if _is_true_sent_end(k):
                extended_end = k
                break

        if extended_end is not None:
            last_idx = extended_end
        else:
            # Step B: forward extension would exceed eff_max_dur or lookahead -> pull back to last completed sentence!
            pulled_back: int | None = None
            min_back_dur = min(float(min_dur) * 0.65, 14.0)
            for k in range(last_idx - 1, first_idx - 1, -1):
                if _is_true_sent_end(k) and (tokens[k].end - new_start) >= min_back_dur:
                    pulled_back = k
                    break
            if pulled_back is not None:
                last_idx = pulled_back

    new_end = min(total_dur, tokens[last_idx].end + float(post_pad_sec))
    if last_idx + 1 < n_tok:
        next_start = tokens[last_idx + 1].start
        new_end = min(new_end, max(tokens[last_idx].end, next_start - 0.04))

    hard_cap = min(59.2, eff_max_dur + float(post_pad_sec) + float(pre_pad_sec))
    if new_end - new_start > hard_cap:
        new_end = new_start + hard_cap

    new_start = round(max(0.0, new_start), 3)
    new_end = round(min(total_dur, max(new_start + 0.5, new_end)), 3)
    return new_start, new_end


def snap_clip_to_sentence_boundaries(
    clip: SelectedShortClip,
    transcript: TranscriptResult,
    min_dur: float = 25.0,
    max_dur: float = 58.0,
) -> SelectedShortClip:
    """Snap a SelectedShortClip's start/end onto clean Whisper sentence boundaries."""
    words = _extract_timed_tokens(transcript)
    if not words:
        return clip
    new_start, new_end = snap_to_sentence_boundaries(
        transcript=transcript,
        start_sec=clip.start_sec,
        end_sec=clip.end_sec,
        min_dur=min_dur,
        max_dur=max_dur,
    )
    return SelectedShortClip(
        start_str=format_hh_mm_ss(new_start),
        end_str=format_hh_mm_ss(new_end),
        start_sec=new_start,
        end_sec=new_end,
        title=clip.title,
        description=clip.description,
        reason=clip.reason,
        score=clip.score,
    )


def _is_outro_or_meta_text(text: str) -> bool:
    """Return True if text contains unmistakable video sign-off, subscribe CTA, or channel meta chatter."""
    norm = re.sub(r"\s+", " ", (text or "").strip())
    if not norm:
        return False
    return any(pat.search(norm) is not None for pat in _OUTRO_AND_META_PATTERNS)


def trim_or_reject_outro_clip(
    clip: SelectedShortClip,
    transcript: TranscriptResult,
    min_keep_dur: float = 20.0,
) -> SelectedShortClip | None:
    """Conservatively strip attached video-end sign-off/CTA sentences from a clip's tail,
    or reject the clip outright if it is predominantly an outro / CTA / channel-meta segment.
    Never trims genuine action/story finales that lack explicit sign-off/CTA phrasing.
    """
    tokens = _extract_timed_tokens(transcript)
    if not tokens:
        if _is_outro_or_meta_text(f"{clip.title} {clip.description}"):
            return None
        return clip

    in_clip = [
        (idx, tok)
        for idx, tok in enumerate(tokens)
        if tok.end > clip.start_sec + 0.02 and tok.start < clip.end_sec - 0.02
    ]
    if not in_clip:
        return clip

    # Partition in-clip tokens into sentences
    sentences: list[tuple[int, int, str]] = []  # (first_global_idx, last_global_idx, text)
    sent_start_pos = 0
    for pos in range(len(in_clip)):
        g_idx, tok = in_clip[pos]
        is_end = (pos == len(in_clip) - 1) or _is_real_sentence_end_word(tok.word)
        if not is_end and (pos + 1) < len(in_clip):
            next_tok = in_clip[pos + 1][1]
            if (next_tok.start - tok.end) >= 0.50 and not _has_incomplete_word_tail(tok.word):
                is_end = True
        if is_end:
            s_g_idx = in_clip[sent_start_pos][0]
            s_text = " ".join(in_clip[p][1].word for p in range(sent_start_pos, pos + 1))
            sentences.append((s_g_idx, g_idx, s_text))
            sent_start_pos = pos + 1

    if not sentences:
        return clip

    flagged = [_is_outro_or_meta_text(stext) for _, _, stext in sentences]
    if not any(flagged):
        return clip

    # Reject whole clip if opening hook or majority of spoken time is outro/CTA/meta chatter
    flagged_dur = sum(
        max(0.1, tokens[e_g].end - tokens[s_g].start)
        for (s_g, e_g, _), is_bad in zip(sentences, flagged)
        if is_bad
    )
    total_spoken = max(
        0.1,
        sum(max(0.1, tokens[e_g].end - tokens[s_g].start) for s_g, e_g, _ in sentences),
    )
    if flagged[0] or (flagged_dur / total_spoken) >= 0.50:
        return None

    # Trim attached trailing outro/farewell sentence(s) from the end of the clip
    keep_until_sent = len(sentences) - 1
    while keep_until_sent >= 0 and flagged[keep_until_sent]:
        keep_until_sent -= 1

    if keep_until_sent < 0:
        return None
    if keep_until_sent == len(sentences) - 1:
        return clip

    last_good_g_idx = sentences[keep_until_sent][1]
    first_bad_g_idx = sentences[keep_until_sent + 1][0]
    total_dur = max(float(transcript.duration_sec or 0.0), float(tokens[-1].end))
    trimmed_end = min(total_dur, tokens[last_good_g_idx].end + 0.18)
    trimmed_end = min(trimmed_end, max(tokens[last_good_g_idx].end, tokens[first_bad_g_idx].start - 0.04))
    trimmed_end = round(trimmed_end, 3)

    if (trimmed_end - clip.start_sec) < float(min_keep_dur):
        return None

    return SelectedShortClip(
        start_str=format_hh_mm_ss(clip.start_sec),
        end_str=format_hh_mm_ss(trimmed_end),
        start_sec=clip.start_sec,
        end_sec=trimmed_end,
        title=clip.title,
        description=clip.description,
        reason=clip.reason,
        score=clip.score,
    )


def _clip_overlap_ratio(a: SelectedShortClip, b: SelectedShortClip) -> float:
    """Return overlap fraction relative to the shorter candidate's duration."""
    inter = min(a.end_sec, b.end_sec) - max(a.start_sec, b.start_sec)
    if inter <= 0.0:
        return 0.0
    shorter = max(0.1, min(a.end_sec - a.start_sec, b.end_sec - b.start_sec))
    return inter / shorter


def select_top_shorts(
    candidates: list[SelectedShortClip],
    max_clips: int = DEFAULT_MAX_SHORTS_CLIPS,
    min_score: float = DEFAULT_MIN_SHORT_SCORE,
    max_overlap_ratio: float = 0.40,
) -> list[SelectedShortClip]:
    """Global quality-gated Shorts selector with zero quota-padding:
    1. Strictly drops every candidate with `score < min_score` (never lowers bar to fill `max_clips`).
    2. Ranks surviving candidates globally from highest score to lowest score.
    3. Deduplicates overlapping windows (`overlap_ratio > max_overlap_ratio`), keeping the higher score.
    4. Applies strict `[:max_clips]` ceiling so `_shorts_01` is the #1 highest-scoring candidate.
    """
    limit = max(0, int(max_clips))
    if limit == 0 or not candidates:
        return []

    bar = float(min_score)
    qualified = [
        c
        for c in candidates
        if c.end_sec > c.start_sec and float(c.score) >= bar
    ]
    if not qualified:
        return []

    ranked = sorted(
        qualified,
        key=lambda c: (
            -round(float(c.score), 4),
            abs(c.duration_sec - 42.5),
            c.start_sec,
        ),
    )

    selected: list[SelectedShortClip] = []
    for cand in ranked:
        if any(_clip_overlap_ratio(cand, kept) > float(max_overlap_ratio) for kept in selected):
            continue
        selected.append(cand)
        if len(selected) >= limit:
            break
    return selected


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
        raw_score = item.get("score") if item.get("score") is not None else item.get("puan")
        score = normalize_candidate_score(raw_score, default_if_missing=7.5)

        raw_clip = SelectedShortClip(
            start_str=format_hh_mm_ss(s_sec),
            end_str=format_hh_mm_ss(e_sec),
            start_sec=round(s_sec, 3),
            end_sec=round(e_sec, 3),
            title=title,
            description=desc,
            reason=reason,
            score=score,
        )
        snapped = snap_clip_to_sentence_boundaries(
            raw_clip,
            transcript,
            min_dur=22.0,
            max_dur=58.0,
        )
        cleaned = trim_or_reject_outro_clip(snapped, transcript, min_keep_dur=20.0)
        if cleaned is None:
            _bump("outro_rejected")
            continue
        if 20.0 <= cleaned.duration_sec <= 59.2:
            parsed.append(cleaned)
            _bump("accepted")
        else:
            _bump("snap_rejected")
    return parsed


# ---------------------------------------------------------------------------
# Engine 1: Local AI (Ollama - 5-min chunks with 1-min overlap)
# ---------------------------------------------------------------------------

def select_clips_ollama(
    transcript: TranscriptResult,
    model_name: str = DEFAULT_OLLAMA_MODEL,
    min_duration: int = 35,
    max_duration: int = 50,
    max_clips: int = DEFAULT_MAX_SHORTS_CLIPS,
    min_score: float = DEFAULT_MIN_SHORT_SCORE,
    base_url: str = OLLAMA_BASE_URL,
    vram_gb: float | None = None,
    progress_callback: Callable[[float], None] | None = None,
    action_energy: dict[str, Any] | None = None,
    action_energy_provider: Callable[[], dict[str, Any] | None] | None = None,
    on_fallback: Callable[[str], None] | None = None,
) -> list[SelectedShortClip]:
    """Analyze transcript in 5-minute (300s) chunks with 1-minute (60s) overlap via Ollama JSON Schema,
    pool all candidates globally, filter strictly by `min_score`, and cap to `[:max_clips]` without quota padding.
    Falls back to `select_clips_fast_no_ai` ONLY on transport/timeout/JSON errors where 0 windows succeeded.
    """
    if not transcript.segments:
        return []

    eff_max_clips = normalize_max_shorts_clips(max_clips)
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
    windows_attempted = 0
    windows_succeeded = 0
    reject_stats: dict[str, int] = {
        "parse_err": 0,
        "dur_rejected": 0,
        "snap_rejected": 0,
        "outro_rejected": 0,
        "accepted": 0,
    }
    last_reason = "no_valid_clips"
    spoken_lang = transcript.language or "auto"
    total_dur_str = format_hh_mm_ss(total_dur)
    eff_base_url = normalize_ollama_url(base_url)
    ollama_options = build_ollama_options(vram_gb=vram_gb)

    try:
        for idx, (w_start, w_end) in enumerate(windows):
            check_cancelled("shorts_ai_ollama")
            chunk_text = transcript.format_timestamped_text(start_sec=w_start, end_sec=w_end)
            if len(chunk_text.strip()) < 30:
                if progress_callback is not None:
                    progress_callback((idx + 1) / len(windows))
                continue

            windows_attempted += 1
            is_tail_window = (total_dur >= 120.0) and (w_end >= total_dur - 45.0)
            tail_guard_note = (
                "TAIL WINDOW WARNING: This window reaches the end of the full video. "
                "Strictly REJECT closing wrap-ups, vehicle/topic summaries, farewells, and subscribe/comment CTAs!\n"
                if is_tail_window
                else ""
            )
            user_prompt = (
                f"Detected spoken language code of video: {spoken_lang}\n"
                f"REMINDER: Generate title, description, and reason strictly in the video's spoken language ({spoken_lang})!\n"
                f"Full video duration: {total_dur_str} | Current window: {format_hh_mm_ss(w_start)} - {format_hh_mm_ss(w_end)}\n"
                f"Target clip duration: {min_duration} - {max_duration} seconds.\n"
                f"{tail_guard_note}"
                "NO QUOTA RULE: Do NOT try to fill a clip count. If this window has no standalone-watchable "
                "moment scoring >= 7.0/10, return `{\"clips\": []}`. Never select outros, summaries, CTAs, or channel meta-chat.\n\n"
                f"Timestamped transcript:\n{chunk_text}"
            )

            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": SYSTEM_INSTRUCTION_MULTILINGUAL},
                    {"role": "user", "content": user_prompt},
                ],
                "format": OLLAMA_CLIP_JSON_SCHEMA,
                "stream": False,
                "think": False,
                "keep_alive": "5m",
                "options": ollama_options,
            }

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

            raw_content = (resp_data.get("message") or {}).get("content") or '{"clips": []}'
            content_str = strip_think_blocks(raw_content) or '{"clips": []}'
            try:
                parsed_json = json.loads(content_str)
                items = parsed_json.get("clips", []) if isinstance(parsed_json, dict) else parsed_json
                if isinstance(items, list):
                    windows_succeeded += 1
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
                else:
                    last_reason = "llm_json_error"
            except json.JSONDecodeError:
                last_reason = "llm_json_error"

            if progress_callback is not None:
                progress_callback((idx + 1) / len(windows))
    finally:
        if windows_attempted > 0:
            unload_ollama_model(model_name, base_url=eff_base_url)

    check_cancelled("shorts_ai_ollama")
    if windows_succeeded > 0 or windows_attempted == 0:
        clips = select_top_shorts(
            all_candidates,
            max_clips=eff_max_clips,
            min_score=min_score,
        )
        _log_shorts_diag(
            f"ai_ok engine=ollama clips={len(clips)} max_clips={eff_max_clips} raw_candidates={raw_count} "
            f"parse_err={reject_stats['parse_err']} dur_rej={reject_stats['dur_rejected']} "
            f"snap_rej={reject_stats['snap_rejected']} outro_rej={reject_stats['outro_rejected']}"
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
        max_clips=eff_max_clips,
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
    max_clips: int = DEFAULT_MAX_SHORTS_CLIPS,
    min_score: float = DEFAULT_MIN_SHORT_SCORE,
    progress_callback: Callable[[float], None] | None = None,
    action_energy: dict[str, Any] | None = None,
    action_energy_provider: Callable[[], dict[str, Any] | None] | None = None,
    on_fallback: Callable[[str], None] | None = None,
    retry_wait_sec: float = 2.5,
) -> list[SelectedShortClip]:
    """Select strong 35-50s Shorts clips using google-genai with unified fallback model rotation,
    strict quality bar (`min_score`), and strict `[:max_clips]` ceiling without quota-padding.
    """
    if not transcript.segments:
        return []

    eff_max_clips = normalize_max_shorts_clips(max_clips)
    reject_stats: dict[str, int] = {
        "parse_err": 0,
        "dur_rejected": 0,
        "snap_rejected": 0,
        "outro_rejected": 0,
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
            max_clips=eff_max_clips,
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
            score: float = Field(
                description="Honest standalone Shorts quality score from 1.0 to 10.0 (only >= 7.0 qualifies)"
            )
            title: str = Field(
                description="Engaging Shorts title strictly in the spoken language of the video"
            )
            description: str = Field(
                description="Shorts description and hashtags strictly in the spoken language of the video"
            )
            reason: str = Field(
                description="Short explanation of why this clip works standalone, in the spoken language of the video"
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
            "NO QUOTA RULE: Do NOT pad to a fixed count. Return ONLY genuinely standalone-watchable moments "
            "(score >= 7.0/10); if 0 moments qualify, return an empty list `[]`.\n"
            "NEVER select video outros/farewells, vehicle/topic wrap-up summaries, like/subscribe/comment CTAs, "
            "or channel meta-planning talk.\n"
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

    parsed_candidates = _parse_raw_clip_items(
        raw_list,
        transcript,
        min_duration,
        max_duration,
        stats=reject_stats,
    )
    clips = select_top_shorts(
        parsed_candidates,
        max_clips=eff_max_clips,
        min_score=min_score,
    )
    if progress_callback is not None:
        progress_callback(1.0)
    _log_shorts_diag(
        f"ai_ok engine=gemini model={succeeded_model} clips={len(clips)} max_clips={eff_max_clips} "
        f"raw_candidates={len(raw_list)} parse_err={reject_stats['parse_err']} "
        f"dur_rej={reject_stats['dur_rejected']} snap_rej={reject_stats['snap_rejected']} "
        f"outro_rej={reject_stats['outro_rejected']}"
    )
    return clips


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
    max_clips: int = DEFAULT_MAX_SHORTS_CLIPS,
    progress_callback: Callable[[float], None] | None = None,
) -> list[SelectedShortClip]:
    """Zero-VRAM / Zero-API clip selector combining speech density + audio energy peaks.
    When speech segments are empty (pure gameplay / muted mic), falls back to sliding
    audio-action-peak windows, strictly capped by `max_clips`.
    """
    segs = transcript.segments
    eff_cap = normalize_max_shorts_clips(max_clips)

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
        cap_silent = min(eff_cap, max(1, min(10, int(total_dur // 240) + 1)))
        min_spacing = 15.0
        selected_fallback: list[SelectedShortClip] = []
        top_score = candidates[0][0] if candidates else 0.0
        for score, clip in candidates:
            if len(selected_fallback) >= cap_silent:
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
    cap_speech = min(eff_cap, max(1, min(10, int(transcript.duration_sec // 240) + 1)))
    min_spacing = 15.0

    selected: list[SelectedShortClip] = []
    top_score = candidates[0][0] if candidates else 0.0

    for score, clip in candidates:
        if len(selected) >= cap_speech:
            break
        if selected and score < top_score * 0.68:
            break
        overlaps = any(
            not (clip.end_sec + min_spacing <= ex.start_sec or clip.start_sec >= ex.end_sec + min_spacing)
            for ex in selected
        )
        if not overlaps:
            snapped = snap_clip_to_sentence_boundaries(clip, transcript, min_dur=22.0, max_dur=58.0)
            cleaned = trim_or_reject_outro_clip(snapped, transcript, min_keep_dur=18.0)
            if cleaned is not None:
                cleaned.score = round(min(10.0, max(7.0, 6.5 + score * 3.0)), 3)
                selected.append(cleaned)

    selected = select_top_shorts(selected, max_clips=cap_speech, min_score=0.0)
    if progress_callback is not None:
        progress_callback(1.0)
    return selected


# ---------------------------------------------------------------------------
# Hardware GPU/VRAM Detection & Ollama Helper Utilities for Shorts Wizard
# ---------------------------------------------------------------------------

def recommend_ollama_for_vram(
    vram_gb: float,
    has_nvidia: bool = True,
    gpu_name: str | None = None,
    vram_mb: int | None = None,
) -> dict[str, Any]:
    """Map detected GPU VRAM to a single clear ★ Recommended Ollama model and tier alternatives."""
    eff_gb = round(max(0.0, float(vram_gb)), 1)
    eff_mb = int(vram_mb) if vram_mb is not None else int(round(eff_gb * 1024))

    if not has_nvidia or eff_mb < 3200 or eff_gb < 3.1:
        return {
            "has_nvidia": False,
            "gpu_name": gpu_name,
            "vram_mb": eff_mb,
            "vram_gb": eff_gb,
            "tier": "no_gpu",
            "recommended_engine": "fast",
            "recommended_models": [],
            "tier_models": [],
            "primary_model": "qwen2.5:3b",
        }
    if eff_gb < 5.5:  # 4 GB and below
        return {
            "has_nvidia": True,
            "gpu_name": gpu_name,
            "vram_mb": eff_mb,
            "vram_gb": eff_gb,
            "tier": "4gb",
            "recommended_engine": "ollama",
            "recommended_models": ["qwen2.5:3b"],
            "tier_models": ["qwen2.5:3b", "qwen3:4b-instruct"],
            "primary_model": "qwen2.5:3b",
        }
    if eff_gb < 7.5:  # 6 GB (5.5–7.4 GB)
        return {
            "has_nvidia": True,
            "gpu_name": gpu_name,
            "vram_mb": eff_mb,
            "vram_gb": eff_gb,
            "tier": "6gb",
            "recommended_engine": "ollama",
            "recommended_models": ["qwen3.5:4b"],
            "tier_models": ["qwen3.5:4b", "qwen3:4b-instruct"],
            "primary_model": "qwen3.5:4b",
        }
    if eff_gb < 9.5:  # 8 GB (7.5–9.4 GB)
        return {
            "has_nvidia": True,
            "gpu_name": gpu_name,
            "vram_mb": eff_mb,
            "vram_gb": eff_gb,
            "tier": "8gb",
            "recommended_engine": "ollama",
            "recommended_models": ["qwen3:8b"],
            "tier_models": ["qwen3:8b", "qwen3.5:4b"],
            "primary_model": "qwen3:8b",
        }
    # 10–12 GB+ (9.5 GB+)
    return {
        "has_nvidia": True,
        "gpu_name": gpu_name,
        "vram_mb": eff_mb,
        "vram_gb": eff_gb,
        "tier": "12gb_plus",
        "recommended_engine": "ollama",
        "recommended_models": ["qwen3.5:9b"],
        "tier_models": ["qwen3.5:9b", "qwen3:14b", "gemma4:12b"],
        "primary_model": "qwen3.5:9b",
    }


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
    return recommend_ollama_for_vram(
        vram_gb=vram_gb,
        has_nvidia=bool(gpu_name and vram_mb >= 3200),
        gpu_name=gpu_name,
        vram_mb=vram_mb,
    )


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
    else:
        for posix_cand in (Path("/usr/local/bin/ollama"), Path("/usr/bin/ollama")):
            if posix_cand.is_file():
                return str(posix_cand)
    return None


def check_ollama_status(base_url: str = OLLAMA_BASE_URL) -> dict[str, Any]:
    """Check if Ollama CLI is installed, if server is running, list installed local models (/api/tags),
    and inspect server version (/api/version) for Qwen 3 / 3.5 compatibility warnings.
    """
    import socket
    from urllib.parse import urlparse

    binary = find_ollama_binary()
    installed_models: list[str] = []
    server_running = False
    ollama_version = ""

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
        try:
            ver_req = urllib.request.Request(f"{api_root}/api/version", method="GET")
            with urllib.request.urlopen(ver_req, timeout=1.5) as ver_resp:
                ver_data = json.loads(ver_resp.read().decode("utf-8"))
                if isinstance(ver_data, dict) and ver_data.get("version"):
                    ollama_version = str(ver_data["version"]).strip()
        except Exception:
            pass
    except Exception:
        server_running = False

    return {
        "installed": binary is not None or server_running,
        "binary": binary,
        "server_running": server_running,
        "models": installed_models,
        "version": ollama_version,
        "version_outdated": is_ollama_version_outdated(ollama_version),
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
