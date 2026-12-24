from __future__ import annotations

from pathlib import Path

from core.subtitle_gen import (
    _escape_ass_text,
    _format_ass_time,
    _format_srt_time,
    _prevent_overlaps,
    SubtitleLine,
    contains_cjk,
    generate_ass_subtitles,
)
from core.transcriber import TranscriptResult, TranscriptSegment, WordTimestamp


def test_contains_cjk_and_time_formatters() -> None:
    assert contains_cjk("你好世界") is True
    assert contains_cjk("Merhaba dünya Привет") is False
    assert _format_ass_time(3661.25) == "1:01:01.25"
    assert _format_srt_time(3661.256) == "01:01:01,256"
    assert _escape_ass_text(r"a\b{c}") == r"a\\b\{c\}"


def test_prevent_overlaps() -> None:
    lines = [
        SubtitleLine(0.0, 2.5, "One"),
        SubtitleLine(2.0, 4.0, "Two"),
    ]
    _prevent_overlaps(lines)
    assert lines[0].end == 2.0


def test_generate_ass_and_srt_turkish_cyrillic_utf8_bom(tmp_path: Path) -> None:
    tr = TranscriptResult(
        video_name="tr.mp4",
        duration_sec=10.0,
        language="tr",
        language_probability=0.99,
        model="large-v3",
        device="cpu",
        segments=[
            TranscriptSegment(
                id=1,
                start=1.0,
                end=4.0,
                text="Şimdi güçlü bir Türkçe cümle kuruyoruz.",
                words=[
                    WordTimestamp("Şimdi", 1.0, 1.4),
                    WordTimestamp("güçlü", 1.5, 1.9),
                    WordTimestamp("bir", 2.0, 2.2),
                    WordTimestamp("Türkçe", 2.3, 2.7),
                    WordTimestamp("cümle", 2.8, 3.2),
                    WordTimestamp("kuruyoruz.", 3.3, 4.0),
                ],
            )
        ],
    )
    ass_path = tmp_path / "sub_tr.ass"
    srt_path = tmp_path / "sub_tr.srt"
    count = generate_ass_subtitles(tr, 1.0, 4.0, ass_path, margin_v=555, srt_path=srt_path)
    assert count >= 2
    raw = ass_path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    ass_text = raw.decode("utf-8-sig")
    assert ",555,1" in ass_text
    assert "Şimdi güçlü bir Türkçe cümle" in ass_text
    assert "-->" in srt_path.read_text(encoding="utf-8")


def test_generate_ass_cjk_character_wrap(tmp_path: Path) -> None:
    cjk_text = "今天我们来测试一下非常长的中文字幕自动换行功能。"
    tr = TranscriptResult(
        video_name="zh.mp4",
        duration_sec=10.0,
        language="zh",
        language_probability=0.99,
        model="large-v3",
        device="cpu",
        segments=[
            TranscriptSegment(
                id=1,
                start=0.0,
                end=6.0,
                text=cjk_text,
                words=[],
            )
        ],
    )
    ass_path = tmp_path / "sub_zh.ass"
    count = generate_ass_subtitles(tr, 0.0, 6.0, ass_path)
    assert count >= 2
    dialogues = [
        line.split(",", 9)[9]
        for line in ass_path.read_text(encoding="utf-8-sig").splitlines()
        if line.startswith("Dialogue:")
    ]
    assert all(len(d) <= 13 for d in dialogues)
