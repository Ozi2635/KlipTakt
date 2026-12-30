"""HUD-friendly 9:16 vertical .ass subtitle generator with full CJK (Chinese character-level wrapping)
and Cyrillic/Turkish/German font compatibility (eliminates tofu boxes □□□).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess

from core.transcriber import TranscriptResult, WordTimestamp

WESTERN_PUNCT_END = (".", "?", "!", ":", ";", "…")
CJK_PUNCT_ALL = set("。？！，、；：…—")
CJK_PUNCT_STRONG = set("。？！；：")


@dataclass
class SubtitleLine:
    start: float
    end: float
    text: str


def contains_cjk(text: str) -> bool:
    """Return True if text contains any CJK Unified Ideographs or CJK punctuation."""
    for ch in text:
        code = ord(ch)
        if (
            0x4E00 <= code <= 0x9FFF
            or 0x3400 <= code <= 0x4DBF
            or 0x3000 <= code <= 0x303F
            or 0xFF00 <= code <= 0xFFEF
        ):
            return True
    return False


def _select_linux_font(is_cjk: bool) -> str:
    """Pick an installed Linux/POSIX font via fc-match or system font directories."""
    if is_cjk:
        return "Noto Sans CJK SC"

    candidates = (
        ("Noto Sans", "notosans"),
        ("DejaVu Sans", "dejavusans"),
        ("Liberation Sans", "liberationsans"),
    )

    fc_match = shutil.which("fc-match")
    if fc_match:
        for family, _ in candidates:
            try:
                res = subprocess.run(
                    [fc_match, "-f", "%{family}", family],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=2,
                )
                if res.returncode == 0 and family.lower() in (res.stdout or "").lower():
                    return family
            except Exception:
                break

    font_dirs = [Path("/usr/share/fonts"), Path.home() / ".local" / "share" / "fonts"]
    found_names: list[str] = []
    for fdir in font_dirs:
        if not fdir.is_dir():
            continue
        try:
            for p in fdir.rglob("*"):
                if p.suffix.lower() in {".ttf", ".otf", ".ttc"}:
                    found_names.append(p.stem.lower().replace("-", "").replace("_", "").replace(" ", ""))
        except OSError:
            continue

    if found_names:
        for family, token in candidates:
            if any(token in name for name in found_names):
                return family

    return "Noto Sans"


def select_compatible_font(language: str, sample_text: str) -> str:
    """Automatically choose a CJK- or Cyrillic/Latin-capable system font so boxes (□□□) never appear."""
    is_cjk = (language or "").lower().startswith(("zh", "ja", "ko")) or contains_cjk(sample_text)

    if os.name == "nt":
        win_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        if is_cjk:
            # Check installed Windows CJK fonts in priority order
            candidates = [
                ("msyhbd.ttc", "Microsoft YaHei"),
                ("msyh.ttc", "Microsoft YaHei"),
                ("NotoSansCJK-Bold.ttc", "Noto Sans CJK SC"),
                ("simhei.ttf", "SimHei"),
                ("simsun.ttc", "SimSun"),
            ]
            for filename, family in candidates:
                if (win_dir / filename).is_file():
                    return family
            return "Microsoft YaHei"

        # Cyrillic, Turkish, German, English: Arial & Segoe UI on Windows cover all glyphs cleanly
        if (win_dir / "arialbd.ttf").is_file() or (win_dir / "arial.ttf").is_file():
            return "Arial"
        return "Segoe UI"

    # Linux / POSIX fallback
    return _select_linux_font(is_cjk=is_cjk)


def generate_ass_subtitles(
    transcript: TranscriptResult,
    clip_start_sec: float,
    clip_end_sec: float,
    ass_path: Path,
    margin_v: int = 520,
    font_size: int = 66,
    srt_path: Path | None = None,
) -> int:
    """Generate 0-based vertical 1080x1920 .ass subtitles (UTF-8 BOM) for a Shorts clip."""
    clip_duration = max(0.1, clip_end_sec - clip_start_sec)
    sample_parts: list[str] = []
    for seg in transcript.segments:
        if seg.end >= clip_start_sec and seg.start <= clip_end_sec:
            sample_parts.append(seg.text)
    sample_text = " ".join(sample_parts)
    is_cjk = (transcript.language or "").lower().startswith(("zh", "ja", "ko")) or contains_cjk(
        sample_text
    )

    if is_cjk:
        lines = _build_cjk_lines(transcript, clip_start_sec, clip_end_sec, clip_duration)
    else:
        lines = _build_word_lines(transcript, clip_start_sec, clip_end_sec, clip_duration)

    font_family = select_compatible_font(transcript.language, sample_text)
    ass_content = _render_ass_document(
        lines=lines,
        font_family=font_family,
        font_size=font_size,
        margin_v=margin_v,
    )
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    # UTF-8 with BOM ensures libass on Windows renders Turkish, Cyrillic, German, and Chinese cleanly
    ass_path.write_text(ass_content, encoding="utf-8-sig")

    if srt_path is not None and lines:
        srt_path.parent.mkdir(parents=True, exist_ok=True)
        srt_path.write_text(_render_srt_document(lines), encoding="utf-8")

    return len(lines)


def _expand_to_character_tokens(
    token_text: str,
    rel_start: float,
    rel_end: float,
) -> list[WordTimestamp]:
    """Interpolate unspaced CJK text into character-level timed units while preserving Latin runs."""
    units = re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[^\s]", token_text)
    if not units:
        return []
    total_weight = max(1, sum(len(u) for u in units))
    span = max(0.08, rel_end - rel_start)
    cursor = rel_start
    out: list[WordTimestamp] = []
    for u in units:
        dur = span * (len(u) / total_weight)
        nxt = round(cursor + dur, 3)
        out.append(WordTimestamp(word=u, start=round(cursor, 3), end=max(round(cursor + 0.04, 3), nxt)))
        cursor = nxt
    return out


def _build_cjk_lines(
    transcript: TranscriptResult,
    clip_start: float,
    clip_end: float,
    clip_duration: float,
    max_chars_per_line: int = 11,
) -> list[SubtitleLine]:
    """Character-based line splitter (10-12 chars + punctuation) for unspaced Chinese transcripts."""
    char_tokens: list[WordTimestamp] = []

    for seg in transcript.segments:
        if seg.end < clip_start or seg.start > clip_end:
            continue
        if seg.words:
            for w in seg.words:
                mid = 0.5 * (w.start + w.end)
                if clip_start <= mid <= clip_end:
                    r_start = max(0.0, round(w.start - clip_start, 3))
                    r_end = min(clip_duration, round(max(r_start + 0.08, w.end - clip_start), 3))
                    if len(w.word) > 2 and contains_cjk(w.word):
                        char_tokens.extend(_expand_to_character_tokens(w.word, r_start, r_end))
                    else:
                        char_tokens.append(WordTimestamp(word=w.word, start=r_start, end=r_end))
        else:
            r_start = max(0.0, round(seg.start - clip_start, 3))
            r_end = min(clip_duration, round(max(r_start + 0.25, seg.end - clip_start), 3))
            char_tokens.extend(_expand_to_character_tokens(seg.text, r_start, r_end))

    if not char_tokens:
        return []

    lines: list[SubtitleLine] = []
    active: list[WordTimestamp] = []
    active_chars = 0

    def _flush_cjk() -> None:
        nonlocal active, active_chars
        if not active:
            return
        parts: list[str] = []
        for idx, tok in enumerate(active):
            if idx > 0 and tok.word.isascii() and active[idx - 1].word.isascii():
                parts.append(" " + tok.word)
            else:
                parts.append(tok.word)
        txt = "".join(parts).strip(" ，、")
        if txt:
            s_t = active[0].start
            e_t = max(active[-1].end, round(s_t + 0.35, 3))
            lines.append(SubtitleLine(start=s_t, end=e_t, text=txt))
        active = []
        active_chars = 0

    for tok in char_tokens:
        if active:
            prev = active[-1]
            pause = tok.start - prev.end
            prev_last_char = prev.word[-1] if prev.word else ""
            hit_strong_punct = prev_last_char in CJK_PUNCT_STRONG or prev.word.endswith(WESTERN_PUNCT_END)
            hit_soft_punct = prev_last_char in CJK_PUNCT_ALL and active_chars >= 6
            too_long = (active_chars + len(tok.word)) > max_chars_per_line and tok.word not in CJK_PUNCT_ALL
            long_pause = pause >= 0.45

            if hit_strong_punct or hit_soft_punct or too_long or long_pause:
                _flush_cjk()

        # Skip leading CJK commas/stops at the start of a fresh subtitle line
        if not active and tok.word in CJK_PUNCT_ALL:
            continue
        active.append(tok)
        active_chars += len(tok.word)

    _flush_cjk()
    _prevent_overlaps(lines)
    return lines


def _build_word_lines(
    transcript: TranscriptResult,
    clip_start: float,
    clip_end: float,
    clip_duration: float,
) -> list[SubtitleLine]:
    """Word-level short line grouper for Turkish, English, German, and Russian vertical subtitles."""
    words: list[WordTimestamp] = []

    for seg in transcript.segments:
        if seg.end < clip_start or seg.start > clip_end:
            continue
        if seg.words:
            for w in seg.words:
                mid = 0.5 * (w.start + w.end)
                if clip_start <= mid <= clip_end:
                    r_start = max(0.0, round(w.start - clip_start, 3))
                    r_end = min(clip_duration, round(max(r_start + 0.12, w.end - clip_start), 3))
                    words.append(WordTimestamp(word=w.word, start=r_start, end=r_end))
        else:
            r_start = max(0.0, round(seg.start - clip_start, 3))
            r_end = min(clip_duration, round(max(r_start + 0.30, seg.end - clip_start), 3))
            words.append(WordTimestamp(word=seg.text, start=r_start, end=r_end))

    if not words:
        return []

    lines: list[SubtitleLine] = []
    active: list[WordTimestamp] = []

    def _flush_words() -> None:
        nonlocal active
        if not active:
            return
        txt = " ".join(k.word for k in active).strip()
        s_t = active[0].start
        e_t = max(active[-1].end, round(s_t + 0.35, 3))
        lines.append(SubtitleLine(start=s_t, end=e_t, text=txt))
        active = []

    for w in words:
        if active:
            prev = active[-1]
            pause = w.start - prev.end
            cur_len = sum(len(k.word) for k in active) + len(active) - 1
            new_len = cur_len + 1 + len(w.word)

            sentence_ended = prev.word.endswith(WESTERN_PUNCT_END)
            # German/Russian words tend to be longer, cap at 28 chars or 5 words so lines stay centered
            too_long = len(active) >= 5 or new_len > 28
            long_pause = pause >= 0.45

            if sentence_ended or too_long or long_pause:
                _flush_words()

        active.append(w)

    _flush_words()
    _prevent_overlaps(lines)
    return lines


def _prevent_overlaps(lines: list[SubtitleLine]) -> None:
    for i in range(len(lines) - 1):
        if lines[i].end > lines[i + 1].start:
            lines[i].end = lines[i + 1].start


def _format_ass_time(seconds: float) -> str:
    centis = max(0, int(round(seconds * 100)))
    hours = centis // 360000
    rem = centis % 360000
    mins = rem // 6000
    rem %= 6000
    secs = rem // 100
    cs = rem % 100
    return f"{hours}:{mins:02d}:{secs:02d}.{cs:02d}"


def _format_srt_time(seconds: float) -> str:
    millis = max(0, int(round(seconds * 1000)))
    hours = millis // 3600000
    rem = millis % 3600000
    mins = rem // 60000
    rem %= 60000
    secs = rem // 1000
    ms = rem % 1000
    return f"{hours:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def _render_ass_document(
    lines: list[SubtitleLine],
    font_family: str = "Arial",
    font_size: int = 66,
    margin_v: int = 520,
) -> str:
    header = f"""\
[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_family},{int(font_size)},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,3.6,0,2,70,70,{int(margin_v)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    for line in lines:
        s_str = _format_ass_time(line.start)
        e_str = _format_ass_time(line.end)
        events.append(f"Dialogue: 0,{s_str},{e_str},Default,,0,0,0,,{_escape_ass_text(line.text)}")
    return header + "\n".join(events) + "\n"


def _render_srt_document(lines: list[SubtitleLine]) -> str:
    blocks: list[str] = []
    for idx, line in enumerate(lines, start=1):
        blocks.append(
            f"{idx}\n{_format_srt_time(line.start)} --> {_format_srt_time(line.end)}\n{line.text}"
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")
